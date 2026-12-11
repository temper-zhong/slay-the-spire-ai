"""Run the four baseline arms and paired v2 arms for Defect and Watcher."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from headless_reward_ab import CHECKPOINT, NUM_ENVS, ROOT, evaluate, read_json, simulator, summarize, train_branch, worker_roots
from supervisor import atomic_json

PAIRED = {'DEFECT', 'WATCHER'}
COUNT_FIELDS = ('attempted', 'completed', 'truncated', 'wins', 'decisions')


def evaluation_panel(root, config, count):
    seeds = [int(line) for line in (root / 'seeds/eval_100.txt').read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    known = set(seeds)
    if len(known) != len(seeds):
        raise ValueError(f'Duplicate seeds in the evaluation panel for {root}')
    next_seed = config['evaluation_seed_start']
    while len(seeds) < count:
        if next_seed not in known:
            seeds.append(next_seed)
        next_seed += 1
    return seeds[:count]


def worker(directory, name):
    manifest = read_json(directory / 'manifest.json')
    spec = manifest['arms'][name]
    character = spec['character']
    root = worker_roots()[character]
    config = read_json(root / 'project.json')['initial_experiment']
    os.environ['SPIRE_CHARACTER'] = character
    native = simulator()
    target = directory / name
    state_path = target / 'progress.json'
    state = {'character': character, 'arm': spec['arm'], 'reward': spec['reward'],
             'phase': 'training', 'pid': os.getpid(), 'goal_attempts': manifest['train_games']}
    recovery = manifest.get('recovery', {}).get(name)
    initial = spec.get('previous_counts', {})
    resume = recovery or spec
    previous = resume.get('previous_counts', {})
    expected_update = resume.get('previous_update')
    multiselect_guard = manifest.get('multiselect_guard', False)

    def cumulative(metrics):
        totals = {**metrics, **{key: previous.get(key, 0) + metrics[key] for key in COUNT_FIELDS}}
        totals['segment_attempted'] = totals['attempted'] - initial.get('attempted', 0)
        if recovery:
            totals['retained_attempts'] = recovery['retained_attempts']
            totals['recovery_attempted'] = metrics['attempted']
        return totals

    def publish(metrics):
        state.update(metrics, heartbeat_at=time.time())
        try:
            atomic_json(state_path, state)
        except PermissionError:
            print(f'{name}: progress file temporarily unavailable; will retry on the next update', flush=True)

    def publish_training(metrics):
        if expected_update is not None and metrics['start_updates'] != expected_update:
            raise RuntimeError(f'{name}: expected checkpoint update {expected_update}, got {metrics["start_updates"]}')
        publish(cumulative(metrics))

    try:
        trainer, segment = train_branch(
            native, config, directory / resume['snapshot'], target / 'policy.pt',
            spec['reward'], resume['seed'], games=manifest['train_games'] - previous.get('attempted', 0),
            publish=publish_training, multiselect_guard=multiselect_guard,
            history_dir=target / recovery['history_directory'] if recovery else None,
        )
        training = cumulative(segment)
        result = {**spec, 'training': training, 'segment': segment}
        if recovery:
            result['recovery'] = recovery
        if character in PAIRED:
            seeds = evaluation_panel(root, config, manifest['eval_games'])
            episodes = []
            for offset in range(0, len(seeds), 128):
                publish({**training, 'phase': 'evaluating', 'eval_done': len(episodes),
                         'eval_target': len(seeds)})
                episodes.extend(evaluate(native, config, trainer, seeds[offset:offset + 128],
                                         multiselect_guard=multiselect_guard))
            result.update(evaluation=summarize(episodes), episodes=episodes)
            publish({'eval_done': len(episodes)})
        atomic_json(target / 'result.json', result)
        publish({**training, 'phase': 'complete'})
    except Exception as error:
        publish({'phase': 'failed', 'error': str(error)})
        raise


def compare_episodes(character, a, b):
    matched = list(zip(a, b, strict=True))
    if any(left['seed'] != right['seed'] for left, right in matched):
        raise RuntimeError(f'{character}: evaluation seed mismatch')
    return {'B_minus_A_mean_floor': round(sum(
        right['floor'] - left['floor'] for left, right in matched
    ) / len(matched), 3), 'A': summarize(a), 'B': summarize(b)}


def collect_results(directory, manifest):
    arms = {}
    comparisons = {}
    for name in manifest['arms']:
        target = directory / name
        state = read_json(target / 'progress.json')
        result = read_json(target / 'result.json')
        if result.get('training'):
            state = {**state, **result['training'], 'phase': 'complete', 'training': result['training']}
            if result.get('evaluation'):
                state.update(evaluation=result['evaluation'], eval_done=result['evaluation']['games'])
        arms[name] = state
    for character in manifest['arms_by_character']:
        if character not in PAIRED:
            continue
        a = read_json(directory / f'{character}_A/result.json').get('episodes')
        b = read_json(directory / f'{character}_B/result.json').get('episodes')
        if a is None or b is None:
            continue
        comparisons[character] = compare_episodes(character, a, b)
    return {'arms': arms, 'comparisons': comparisons, 'heartbeat_at': time.time()}


def prepare_manifest(directory, roots, train_games, eval_games, resume):
    manifest = {'train_games': train_games, 'eval_games': eval_games, 'arms': {}, 'arms_by_character': {}}
    previous_manifest = read_json(resume / 'manifest.json') if resume else {}
    previous_summary = read_json(resume / 'summary.json') if resume else {}
    for index, (character, root) in enumerate(roots.items()):
        manifest['arms_by_character'][character] = {}
        slots = [('A', 'baseline'), ('B', 'v2')] if character in PAIRED else [('A', 'baseline')]
        seed = 100_000_000 + index * 100_000_000
        source = root / CHECKPOINT
        if resume:
            previous_seeds = []
            for arm, reward in slots:
                name = f'{character}_{arm}'
                old_spec = previous_manifest.get('arms', {}).get(name, {})
                old_state = previous_summary.get('arms', {}).get(name, {})
                if old_spec.get('reward') != reward or old_state.get('phase') != 'complete':
                    raise ValueError(f'{name}: previous arm is missing, unfinished or uses the wrong reward')
                if old_state['attempted'] >= train_games:
                    raise ValueError(f'{name}: target must exceed the {old_state["attempted"]} previous attempts')
                previous_seeds.append(old_spec['seed'] + old_state['decisions'] + NUM_ENVS)
            seed = max(previous_seeds)
        else:
            shared_snapshot = directory / character / 'start.pt'
            shared_snapshot.parent.mkdir()
            shutil.copyfile(source, shared_snapshot)

        for arm, reward in slots:
            name = f'{character}_{arm}'
            (directory / name).mkdir()
            spec = {'character': character, 'arm': arm, 'reward': reward, 'seed': seed}
            if resume:
                old_state = previous_summary['arms'][name]
                snapshot = directory / name / 'start.pt'
                shutil.copyfile(resume / name / 'policy.pt', snapshot)
                spec.update(previous_counts={key: old_state[key] for key in COUNT_FIELDS},
                            previous_update=old_state['end_updates'])
            else:
                snapshot = shared_snapshot
            spec.update(snapshot=snapshot.relative_to(directory).as_posix(),
                        checkpoint_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
            manifest['arms'][name] = spec
    if resume:
        manifest['resumed_from'] = resume.name
    return manifest


def run(train_games, eval_games, resume=None, *, multiselect_guard=False):
    simulator()
    if resume:
        resume = resume.resolve()
        resume.relative_to(ROOT / 'reports')
    roots = worker_roots()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory = ROOT / 'reports' / f'headless_reward_fleet_{stamp}'
    directory.mkdir(parents=True)
    manifest = prepare_manifest(directory, roots, train_games, eval_games, resume)
    manifest['multiselect_guard'] = multiselect_guard
    atomic_json(directory / 'manifest.json', manifest)
    print(f'Report: {directory}', flush=True)
    run_workers(directory, manifest, manifest['arms'])


def run_workers(directory, manifest, names):
    workers = {}
    failures = {}
    for name in names:
        with (directory / name / 'worker.log').open('a', encoding='utf-8') as log:
            workers[name] = subprocess.Popen(
                [sys.executable, '-X', 'faulthandler', '-u', str(Path(__file__)), '--worker', name,
                 '--directory', str(directory)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
    while workers:
        for name, process in list(workers.items()):
            code = process.poll()
            if code is None:
                continue
            state_path = directory / name / 'progress.json'
            if code:
                state = read_json(state_path)
                state.update(phase='failed', exit_code=code)
                failures[name] = state
                try:
                    atomic_json(state_path, state)
                except PermissionError:
                    print(f'{name}: reporting failure in the fleet summary', flush=True)
            del workers[name]
        summary = collect_results(directory, manifest)
        summary['arms'].update(failures)
        try:
            atomic_json(directory / 'summary.json', summary)
        except PermissionError:
            if not workers:
                raise
            print('Fleet summary temporarily unavailable; will retry on the next refresh', flush=True)
        if workers:
            time.sleep(5)
    if any(state.get('phase') != 'complete' for state in summary['arms'].values()):
        raise SystemExit(f'An arm failed. See {directory}')
    print(f'Completed: {directory / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=1000, help='cumulative training attempts per arm, including truncations')
    parser.add_argument('--eval-games', type=int, default=1000, help='held-out games per arm for each A/B pair')
    parser.add_argument('--resume', type=Path, help='resume each arm from a finished experiment directory in reports')
    parser.add_argument('--multiselect-guard', action='store_true', help='prevent combat multi-select loops')
    parser.add_argument('--worker')
    parser.add_argument('--directory', type=Path)
    args = parser.parse_args()
    if args.worker:
        if not args.directory:
            parser.error('worker requires its experiment directory')
        worker(args.directory, args.worker)
    else:
        if min(args.games, args.eval_games) < 1:
            parser.error('game counts must be positive')
        run(args.games, args.eval_games, args.resume, multiselect_guard=args.multiselect_guard)


if __name__ == '__main__':
    main()
