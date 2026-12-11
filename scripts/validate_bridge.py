"""Check encoder/action contracts against recorded REAL game messages.

This is an interface check, not a gameplay evaluation or a win-rate estimate.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'external' / 'AscensionAI' / 'scripts'),
                str(ROOT / 'external' / 'AscensionAI' / 'external' / 'spirecomm')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts' / 'bridge_validation.json')
    args = parser.parse_args()
    import numpy as np
    import torch
    from spirecomm.spire.game import Game
    from obs_encoder import OBS_SIZE, encode_game_state
    from sts_gym_env import NUM_ACTIONS, compute_action_mask
    from ppo_model import PPOTrainer
    torch.set_num_threads(2)
    trainer = PPOTrainer(OBS_SIZE, NUM_ACTIONS, net_arch=(256, 256), activation='tanh')
    if args.model:
        trainer.load(str(args.model))
    checked = 0
    for line in args.recording.open(encoding='utf-8'):
        event = json.loads(line)
        if event['direction'] != 'from_game':
            continue
        message = json.loads(event['line'])
        if not message.get('in_game'):
            continue
        game = Game.from_json(message['game_state'], message.get('available_commands', []))
        obs, mask = encode_game_state(game), compute_action_mask(game)
        assert obs.shape == (OBS_SIZE,) and np.isfinite(obs).all()
        assert mask.shape == (NUM_ACTIONS,) and mask.any()
        action, log_prob, value = trainer.predict(obs, mask)
        assert mask[action] and np.isfinite([log_prob, value]).all()
        probabilities, _ = trainer.action_probabilities(obs, mask)
        assert np.isclose(probabilities.sum(), 1.0)
        assert np.all(probabilities[~mask] == 0)
        altered = copy.deepcopy(message['game_state'])
        altered['seed'] = 1234567890123456789
        if altered.get('combat_state'):
            altered['combat_state']['draw_pile'] = list(reversed(altered['combat_state'].get('draw_pile', [])))
        altered_game = Game.from_json(altered, message.get('available_commands', []))
        np.testing.assert_array_equal(obs, encode_game_state(altered_game))
        checked += 1
    assert checked > 0, 'No real in-game observations were checked'
    result = {'real_states_checked': checked, 'observation_size': OBS_SIZE, 'actions': NUM_ACTIONS,
              'finite_observations': True, 'sampled_actions_legal': True,
              'hidden_seed_and_draw_order_invariant': True,
              'model_checkpoint': str(args.model) if args.model else None,
              'purpose': 'Interface contract verification only; not gameplay performance.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
