"""Train the four independent A0 policies with the native sts_lightspeed environment."""
from __future__ import annotations

import argparse
from collections import deque
import csv
import errno
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from seed_history import SeedHistory
from supervisor import ProjectLock, atomic_json, read_json

ROOT = Path(__file__).resolve().parent
MODULE_DIR = ROOT / 'runtime/sts_lightspeed/build'
CHECKPOINT = 'checkpoints/policy_headless.pt'
STATE = 'artifacts/headless_state.json'
LOCK = 'artifacts/headless.lock'
STOP = 'artifacts/headless.stop'
METRICS = 'logs/headless_training.csv'
BOOT_LOG = 'logs/headless.log'
NUM_ENVS = 16
ROLLOUT_STEPS = 128
MAX_EPISODE_STEPS = 4000


def simulator():
    sys.path.insert(0, str(MODULE_DIR))
    try:
        import sts_env
    except ImportError as error:
        raise RuntimeError('Build sts_env for this Python using scripts/build_headless.ps1') from error
    finally:
        sys.path.pop(0)
    if sts_env.OBS_VERSION != 3 or sts_env.N_ACTIONS != 146:
        raise RuntimeError('Unexpected sts_lightspeed observation or action schema')
    return sts_env


def status(root):
    import msvcrt
    import psutil

    state = read_json(root / STATE)
    heartbeat_age = time.time() - state.get('heartbeat_at', 0)
    alive = False
    try:
        process = psutil.Process(state['pid'])
        alive = abs(process.create_time() - state['process_created_at']) < 1
    except (psutil.Error, KeyError, TypeError, ValueError):
        # A restricted status caller may be unable to enumerate a detached worker.
        if state.get('phase') == 'training' and heartbeat_age < 60:
            try:
                with (root / LOCK).open('r+b') as lock:
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    except OSError as error:
                        alive = error.errno == errno.EACCES
                    else:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    return {**state, 'alive': alive, 'checkpoint': str(root / CHECKPOINT),
            'heartbeat_age_seconds': round(heartbeat_age) if state else None}


def request_stop(root):
    atomic_json(root / STOP, {'requested_at': time.time()})


def start_background(root):
    current = status(root)
    if current['alive']:
        return current
    (root / 'logs').mkdir(exist_ok=True)
    started_at = time.time()
    with (root / BOOT_LOG).open('a', encoding='utf-8') as log:
        child = subprocess.Popen(
            [sys.executable, '-X', 'faulthandler', '-u', str(Path(__file__)), 'run', str(root)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = status(root)
        # A Windows venv launcher can report its own PID, not Python's PID.
        if current.get('heartbeat_at', 0) > started_at and current['alive']:
            return current
        if child.poll() is not None:
            break
        time.sleep(0.15)
    raise RuntimeError(f'Simulator worker failed to start. See {root / BOOT_LOG}')


class SeedRecordingEnv:
    def __init__(self, env, history):
        self.env = env
        self.history = history
        self.new_slots = slice(None)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        if self.new_slots is not None:
            self.history.append(self.env.seed[self.new_slots].tolist())
        invalid = self.env.step(actions)
        ended = self.env.terminated | self.env.truncated
        # An auto-reset slot only counts when its new game receives a decision.
        self.new_slots = ended.astype(bool) if ended.any() else None
        return invalid


def training_environment(native, config, num_envs, seed_base, history, *, multiselect_guard=False):
    env = native.VecEnv(num_envs, config['ascension'], threads=1, max_steps=MAX_EPISODE_STEPS,
                        final_act=config['act4_heart'], record=True, characters=config['character'])
    env.reset(list(range(seed_base, seed_base + num_envs)))
    if multiselect_guard:
        from headless_multiselect import GuardedEnv
        env = GuardedEnv(native, env, fixed_discard_adjustment_limit=config.get('fixed_discard_adjustment_limit'))
    return SeedRecordingEnv(env, history)


def rollout(env, trainer, horizon, global_offset, stop_requested, reward=None, episode_limit=None):
    import numpy as np
    import torch

    from ppo_model import GameBuffer
    if reward is None:
        from headless_rewards import baseline
        reward = baseline

    n, obs_size = env.obs.shape
    shape = (horizon, n)
    observations = np.empty((*shape, obs_size), dtype=np.float32)
    masks = np.empty((*shape, trainer.n_actions), dtype=bool)
    rewards = np.empty(shape, dtype=np.float32)
    ends = np.empty(shape, dtype=bool)
    values = np.empty(shape, dtype=np.float32)
    log_probs = np.empty(shape, dtype=np.float32)
    actions = np.empty(shape, dtype=np.int32)
    episodes = []

    with torch.no_grad():
        for step in range(horizon):
            before = env.obs[:, global_offset:global_offset + 9].copy()
            np.arcsinh(env.obs, out=observations[step])
            observations[step] /= 3.0
            masks[step] = env.mask
            if not masks[step].any(axis=1).all():
                raise RuntimeError('Simulator offered no legal action')
            features = trainer.shared(torch.from_numpy(observations[step]))
            logits = trainer.policy_head(features).masked_fill(~torch.from_numpy(masks[step]), -1e8)
            distribution = torch.distributions.Categorical(logits=logits)
            chosen = distribution.sample()
            actions[step] = chosen.numpy()
            log_probs[step] = distribution.log_prob(chosen).numpy()
            values[step] = trainer.value_head(features).squeeze(-1).numpy()

            if env.step(actions[step]):
                raise RuntimeError('Simulator rejected a masked legal action')
            terminated = env.terminated.astype(bool)
            truncated = env.truncated.astype(bool)
            ended = terminated | truncated
            after = env.obs[:, global_offset:global_offset + 9].copy()
            after[ended] = env.final_obs[ended, global_offset:global_offset + 9]
            rewards[step] = reward(before, after, terminated, env.won)
            ends[step] = ended
            if ended.any():
                episodes.extend(env.pop_episodes())

            # PPO's GameBuffer expects a single sequence. Add the critic bootstrap
            # to cut transitions, then mark each slot boundary as a sequence end.
            reached_limit = episode_limit is not None and len(episodes) >= episode_limit
            last = step + 1 == horizon or reached_limit or stop_requested()
            bootstrap = ~terminated if last else truncated
            if bootstrap.any():
                next_obs = env.obs.copy()
                next_obs[truncated] = env.final_obs[truncated]
                encoded = np.arcsinh(next_obs[bootstrap]) / 3.0
                next_value = trainer.value_head(trainer.shared(torch.from_numpy(encoded)))
                rewards[step, bootstrap] += trainer.gamma * next_value.squeeze(-1).numpy()
            if last:
                ends[step] = True
                break

    buffer = GameBuffer()
    for name, data in (
        ('observations', observations), ('actions', actions), ('rewards', rewards),
        ('dones', ends), ('action_masks', masks), ('log_probs', log_probs), ('values', values),
    ):
        setattr(buffer, name, np.concatenate(data[:step + 1].swapaxes(0, 1), axis=0))
    return buffer, episodes


def make_trainer(native, checkpoint):
    import torch

    torch.set_num_threads(1)
    upstream = str(ROOT / 'external/AscensionAI/scripts')
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from ppo_model import PPOTrainer

    trainer = PPOTrainer(native.OBS_SIZE, native.N_ACTIONS, lr=1e-4, gamma=0.995,
                         batch_size=256, clip_range=0.15)
    if checkpoint.exists():
        trainer.load(str(checkpoint))
    return trainer


def save_checkpoint(trainer, checkpoint):
    for attempt in range(5):
        try:
            trainer.save(str(checkpoint))
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def train(root, num_envs, horizon, update_limit):
    import psutil
    import torch

    native = simulator()
    config = read_json(root / 'project.json')['initial_experiment']
    character = config['character']
    os.environ['SPIRE_CHARACTER'] = character
    seed_base = secrets.randbits(48)
    torch.manual_seed(seed_base)
    checkpoint = root / CHECKPOINT
    trainer = make_trainer(native, checkpoint)
    start_updates = trainer.total_updates
    start_time = time.time()
    run_id = f'{time.strftime("%Y%m%d_%H%M%S")}_headless_{seed_base}'
    seed_directory = 'data/seed_history/headless'
    recent = deque(maxlen=100)
    state = {
        'backend': 'sts_lightspeed', 'character': character, 'phase': 'training',
        'pid': os.getpid(), 'process_created_at': psutil.Process().create_time(),
        'started_at': start_time, 'updates': start_updates, 'saved_updates': start_updates,
        'num_envs': num_envs, 'transitions': 0, 'games': 0, 'wins': 0, 'truncated': 0,
        'seed_base': seed_base, 'observation_size': native.OBS_SIZE, 'action_size': native.N_ACTIONS,
        'seed_run_id': run_id, 'seed_history': seed_directory,
    }
    stop_path = root / STOP

    def stop_requested():
        return stop_path.exists()

    def publish():
        atomic_json(root / STATE, {**state, 'heartbeat_at': time.time()})

    metrics = root / METRICS
    metrics.parent.mkdir(exist_ok=True)
    try:
        with (
            SeedHistory(root / seed_directory, run_id) as history,
            metrics.open('a', encoding='utf-8', newline='') as handle,
        ):
            env = training_environment(native, config, num_envs, seed_base, history)
            publish()
            writer = csv.DictWriter(handle, fieldnames=[
                'timestamp', 'update', 'seed_base', 'transitions', 'games', 'wins', 'truncated',
                'mean_floor_100', 'act2_rate_100', 'win_rate_100', 'steps_per_second',
                'pg_loss', 'vf_loss', 'approx_kl', 'clip_fraction', 'explained_variance',
            ], extrasaction='ignore')
            if handle.tell() == 0:
                writer.writeheader()
            while not stop_requested() and (not update_limit or trainer.total_updates < start_updates + update_limit):
                buffer, episodes = rollout(env, trainer, horizon, native.OBS_LAYOUT['global'][0], stop_requested)
                stats = trainer.update(buffer)
                if not stats or stats['invalid_action_count']:
                    raise RuntimeError(f'Invalid PPO batch: {stats}')
                completed = [game for game in episodes if not game['truncated']]
                recent.extend(completed)
                state['updates'] = trainer.total_updates
                state['transitions'] += len(buffer)
                state['games'] += len(completed)
                state['wins'] += sum(game['won'] for game in completed)
                state['truncated'] += len(episodes) - len(completed)
                state['steps_per_second'] = round(state['transitions'] / max(time.time() - start_time, 0.001))
                if recent:
                    state['mean_floor_100'] = round(sum(game['floor'] for game in recent) / len(recent), 2)
                    state['act2_rate_100'] = round(sum(game['act'] >= 2 for game in recent) / len(recent), 4)
                    state['win_rate_100'] = round(sum(game['won'] for game in recent) / len(recent), 4)
                if trainer.total_updates == start_updates + 1 or trainer.total_updates % 5 == 0:
                    save_checkpoint(trainer, checkpoint)
                    state['saved_updates'] = trainer.total_updates
                writer.writerow({**stats, **state, 'update': trainer.total_updates, 'timestamp': time.time()})
                handle.flush()
                publish()
        if trainer.total_updates > state['saved_updates']:
            save_checkpoint(trainer, checkpoint)
            state['saved_updates'] = trainer.total_updates
        state['phase'] = 'stopped'
    except Exception as error:
        state.update(phase='error', last_error=str(error))
        raise
    finally:
        publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['run', 'check'])
    parser.add_argument('worker_root', type=Path, nargs='?')
    parser.add_argument('--num-envs', type=int, default=NUM_ENVS)
    parser.add_argument('--rollout-steps', type=int, default=ROLLOUT_STEPS)
    parser.add_argument('--updates', type=int, default=0)
    args = parser.parse_args()
    if args.operation == 'check':
        native = simulator()
        print(json.dumps({'obs': native.OBS_SIZE, 'actions': native.N_ACTIONS, 'characters': native.CHARACTERS}))
        return
    if not args.worker_root or not 2 <= args.num_envs <= 128 or args.rollout_steps < 2 or args.updates < 0:
        parser.error('run requires a worker root, 2–128 environments, ≥2 steps and ≥0 updates')
    from fleet import worker_roots

    root = args.worker_root.resolve()
    if root not in worker_roots().values():
        parser.error('worker root must be listed in fleet.json')
    os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    with ProjectLock(root / LOCK):
        (root / STOP).unlink(missing_ok=True)
        train(root, args.num_envs, args.rollout_steps, args.updates)


if __name__ == '__main__':
    main()
