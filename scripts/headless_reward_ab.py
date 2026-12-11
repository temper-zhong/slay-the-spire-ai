"""Compare two reward functions from a shared checkpoint on held-out simulator seeds."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleet import worker_roots
from headless import (
    CHECKPOINT, MAX_EPISODE_STEPS, NUM_ENVS, ROLLOUT_STEPS, make_trainer, rollout,
    save_checkpoint, simulator, training_environment,
)
from headless_multiselect import GuardedEnv
from headless_rewards import get_reward
from seed_history import SeedHistory
from supervisor import atomic_json, read_json

import numpy as np
import torch


@torch.no_grad()
def evaluate(native, config, trainer, seeds, *, multiselect_guard=False):
    env = native.VecEnv(len(seeds), config['ascension'], threads=1, max_steps=MAX_EPISODE_STEPS,
                        final_act=config['act4_heart'], record=False, characters=config['character'])
    env.reset(seeds)
    if multiselect_guard:
        env = GuardedEnv(native, env, fixed_discard_adjustment_limit=config.get('fixed_discard_adjustment_limit'))
    offset = native.OBS_LAYOUT['global'][0]
    remaining = np.ones(len(seeds), dtype=bool)
    results = [None] * len(seeds)
    for step in range(1, MAX_EPISODE_STEPS + 1):
        mask = env.mask.astype(bool)
        encoded = np.arcsinh(env.obs[remaining]) / 3.0
        features = trainer.shared(torch.from_numpy(encoded))
        logits = trainer.policy_head(features).masked_fill(~torch.from_numpy(mask[remaining]), -1e8)
        actions = mask.argmax(axis=1).astype(np.int32)
        actions[remaining] = logits.argmax(dim=-1).numpy()
        if env.step(actions):
            raise RuntimeError('Simulator rejected a legal evaluation action')
        finished = remaining & (env.terminated.astype(bool) | env.truncated.astype(bool))
        for slot in np.flatnonzero(finished):
            final_state = env.final_obs[slot, offset:offset + 9]
            results[slot] = {
                'seed': seeds[slot], 'floor': int(final_state[3]), 'act': int(final_state[4]),
                'steps': step, 'screen': int(final_state[6]), 'win': bool(env.won[slot]),
                'truncated': bool(env.truncated[slot]),
            }
        remaining[finished] = False
        if not remaining.any():
            return results
    raise RuntimeError('Evaluation did not return a result for every seed')


def summarize(rows):
    return {
        'games': len(rows), 'mean_floor': round(sum(row['floor'] for row in rows) / len(rows), 3),
        'act2_reached': sum(row['act'] >= 2 for row in rows),
        'wins': sum(row['win'] for row in rows),
        'truncated': sum(row['truncated'] for row in rows),
    }


def train_branch(native, config, start, output, variant, seed, updates=None, *, games=None, publish=None,
                 multiselect_guard=False, history_dir=None, commit_checkpoint=None, stop_requested=None):
    if (updates is None) == (games is None):
        raise ValueError('Specify exactly one of updates or games')
    torch.manual_seed(seed)
    np.random.seed(seed % (1 << 32))
    if stop_requested is None:
        stop_requested = lambda: False
    trainer = make_trainer(native, start)
    start_updates = trainer.total_updates
    history_dir = history_dir or output.parent
    seed_directory = history_dir / output.with_suffix('.seeds').name
    episode_directory = history_dir / output.with_suffix('.episodes').name
    run_id = f'{output.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    reward = get_reward(variant, native)
    outcomes = Counter()
    wall_start = time.monotonic()
    step = 0
    saved_steps = 0
    decisions = 0

    def attempts():
        return outcomes['completed'] + outcomes['truncated']

    def progress():
        return {
            'start_updates': start_updates, 'end_updates': trainer.total_updates,
            'decisions': decisions, 'attempted': attempts(),
            'completed': outcomes['completed'], 'truncated': outcomes['truncated'], 'wins': outcomes['wins'],
            'seconds': round(time.monotonic() - wall_start, 1), 'checkpoint': output.name,
            'updates_saved': saved_steps, 'seed_history': seed_directory.relative_to(output.parent).as_posix(),
            'seed_run_id': run_id, 'episode_history': episode_directory.relative_to(output.parent).as_posix(),
            'multiselect_guard': multiselect_guard,
        }

    def checkpoint():
        nonlocal saved_steps
        saved_steps = step
        if commit_checkpoint is None:
            save_checkpoint(trainer, output)
        else:
            commit_checkpoint(trainer, progress())

    with (SeedHistory(seed_directory, run_id) as history,
          SeedHistory(episode_directory, run_id) as episode_history):
        env = training_environment(native, config, NUM_ENVS, seed, history, multiselect_guard=multiselect_guard)
        if publish:
            publish(progress())
        while (step < updates if updates is not None else attempts() < games) and not stop_requested():
            batch, episodes = rollout(env, trainer, ROLLOUT_STEPS, native.OBS_LAYOUT['global'][0],
                                      stop_requested, reward=reward,
                                      episode_limit=games - attempts() if games is not None else None)
            episode_history.append_records([
                {key: game[key] for key in ('seed', 'floor', 'act', 'steps', 'won', 'lost', 'truncated')}
                for game in episodes
            ])
            stats = trainer.update(batch)
            if not stats or stats['invalid_action_count'] or not np.isfinite(stats['vf_loss']):
                raise RuntimeError(f'Invalid PPO update for {variant}: {stats}')
            step += 1
            decisions += len(batch)
            for game in episodes:
                outcomes['truncated' if game['truncated'] else 'completed'] += 1
                outcomes['wins'] += game['won']
            if (publish or commit_checkpoint) and (step == 1 or step % 32 == 0):
                checkpoint()
            if publish and (step == 1 or step % 4 == 0):
                publish(progress())
            if step % 16 == 0 or step == updates:
                target = f'{step}/{updates} updates' if updates is not None else f'{attempts()}/{games} attempts'
                print(f'{variant} seed={seed}: {target}, {outcomes["completed"]} complete, '
                      f'{outcomes["truncated"]} truncated', flush=True)
        checkpoint()
    return trainer, progress()


def main():
    roots = worker_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', choices=roots, default='IRONCLAD')
    parser.add_argument('--updates', type=int, default=48, help='PPO updates per arm per repeat')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--eval-games', type=int, default=100)
    parser.add_argument('--train-seed', type=int, default=30_000_000)
    args = parser.parse_args()
    if min(args.updates, args.repeats, args.eval_games) < 1:
        parser.error('updates, repeats and eval-games must be positive')
    if not 0 <= args.train_seed < 2**32 - args.repeats * 1_000_000:
        parser.error('train-seed and repeat seeds must fit in an unsigned 32-bit value')

    native = simulator()
    root = roots[args.character]
    config = read_json(root / 'project.json')['initial_experiment']
    os.environ['SPIRE_CHARACTER'] = config['character']
    panel = [int(line) for line in (root / 'seeds/eval_100.txt').read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    seeds = panel[:args.eval_games]
    if len(seeds) != args.eval_games or len(set(seeds)) != len(seeds):
        parser.error('the evaluation panel needs a distinct seed for each requested game')
    training_seeds = [args.train_seed + repeat * 1_000_000 for repeat in range(args.repeats)]
    max_seed_delta = NUM_ENVS * (1 + args.updates * ROLLOUT_STEPS)
    if any(start <= seed < start + max_seed_delta for start in training_seeds for seed in seeds):
        parser.error('the training seed range overlaps the held-out evaluation panel')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory = root / 'reports' / f'headless_reward_ab_{stamp}'
    directory.mkdir(parents=True)
    snapshot = directory / 'start.pt'
    shutil.copyfile(root / CHECKPOINT, snapshot)
    print(f'Report: {directory}', flush=True)
    initial = make_trainer(native, snapshot)
    initial_eval = evaluate(native, config, initial, seeds)
    summary = {
        'character': args.character, 'ascension': config['ascension'], 'eval_policy': 'greedy',
        'initial_update': initial.total_updates, 'eval_seeds': seeds,
        'checkpoint_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'initial': summarize(initial_eval), 'initial_episodes': initial_eval, 'repeats': [],
    }
    report = directory / 'summary.json'
    atomic_json(report, summary)
    print(f'Initial held-out evaluation: {summary["initial"]}', flush=True)
    for repeat, seed in enumerate(training_seeds, start=1):
        pair = {'repeat': repeat, 'train_seed': seed}
        summary['repeats'].append(pair)
        for label, variant in (('A', 'baseline'), ('B', 'v2')):
            output = directory / f'{label}{repeat}_{variant}.pt'
            trainer, training = train_branch(native, config, snapshot, output, variant, seed, args.updates)
            rows = evaluate(native, config, trainer, seeds)
            pair[label] = {'reward': variant, 'training': training, 'evaluation': summarize(rows), 'episodes': rows}
            atomic_json(report, summary)
            print(f'{label}{repeat} held-out evaluation: {pair[label]["evaluation"]}', flush=True)
        left = pair['A']['episodes']
        right = pair['B']['episodes']
        pairs = list(zip(left, right, strict=True))
        pair['B_minus_A_floor'] = round(sum(b['floor'] - a['floor'] for a, b in pairs) / len(pairs), 3)
        atomic_json(report, summary)
    print(json.dumps({'report': str(report), 'B_minus_A_floor': [
        pair['B_minus_A_floor'] for pair in summary['repeats']
    ]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
