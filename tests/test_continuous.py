import io
import json
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import agent_entry
import supervisor


class ContinuousTrainingTests(unittest.TestCase):
    def test_watchdog_distinguishes_startup_heartbeat_and_stall(self):
        check = supervisor.restart_reason
        self.assertIsNone(check({}, 'new', 110, 100, 100))
        self.assertIn('expected', check({'run_id': 'old'}, 'new', 300, 100, 290))
        self.assertIn('heartbeat', check({'run_id': 'new', 'updated_at': 100}, 'new', 300, 100, 290))
        self.assertIn('changing', check({'run_id': 'new', 'updated_at': 300}, 'new', 300, 100, 100))
        self.assertIsNone(check({'run_id': 'new', 'updated_at': 300}, 'new', 300, 100, 290))

    def test_project_lock_is_exclusive_and_released(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / 'single.lock'
            with supervisor.ProjectLock(lock):
                with self.assertRaises(RuntimeError):
                    with supervisor.ProjectLock(lock):
                        self.fail('Duplicate owner acquired lock')
            with supervisor.ProjectLock(lock):
                pass

    def test_protocol_is_forwarded_even_when_recording_fails(self):
        class BrokenRecorder:
            def record(self, *args):
                raise OSError('Disk full')
        outgoing = io.StringIO()
        wrapped = agent_entry.RecordedStream(outgoing, BrokenRecorder(), 'to_game')
        wrapped.write('play ')
        wrapped.write('1 0\n')
        self.assertEqual(outgoing.getvalue(), 'play 1 0\n')
        incoming = agent_entry.RecordedStream(io.StringIO('state\n'), BrokenRecorder(), 'from_game')
        self.assertEqual(incoming.readline(), 'state\n')

    def test_protocol_rotation_is_bounded_and_digest_tracks_game_state(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(agent_entry, 'ROOT', Path(directory)):
            recorder = agent_entry.Recorder('continuous_test', 'train', max_bytes=180, backups=2)
            try:
                message = {'game_state': {'floor': 1, 'current_hp': 80, 'screen_type': 'COMBAT',
                                          'combat_state': {'turn': 1}}, 'in_game': True}
                recorder.record('from_game', json.dumps(message))
                initial = recorder.health['state_digest']
                recorder.record('from_game', json.dumps(message))
                self.assertEqual(recorder.health['state_digest'], initial)
                message['game_state']['combat_state']['turn'] = 2
                recorder.record('from_game', json.dumps(message))
                self.assertNotEqual(recorder.health['state_digest'], initial)
                for _ in range(10):
                    recorder.record('to_game', 'state')
                self.assertLessEqual(len(list(recorder.directory.glob('protocol*.jsonl'))), 3)
                health = json.loads((Path(directory) / 'artifacts/health.json').read_text())
                self.assertEqual(health['run_id'], 'continuous_test')
            finally:
                recorder.events.close()

    def test_manual_stop_prevents_even_the_first_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            supervisor.request_stop(root)
            controller = supervisor.Supervisor(root=root)
            fake_spire = types.SimpleNamespace(stop=lambda **kwargs: None,
                                               launch=unittest.mock.Mock(), owned_processes=lambda: [])
            try:
                with patch.dict('sys.modules', {'spire': fake_spire}), patch.object(supervisor.ctypes, 'windll'):
                    controller.run()
                fake_spire.launch.assert_not_called()
                state = supervisor.read_json(root / 'artifacts/continuous_state.json')
                self.assertFalse(state['enabled'])
                self.assertEqual(state['phase'], 'stopped')
                start = time.monotonic()
                self.assertFalse(controller.wait(60))
                self.assertLess(time.monotonic() - start, 1)
            finally:
                for handler in list(controller.logger.handlers):
                    handler.close()
                    controller.logger.removeHandler(handler)

    def test_corrupt_checkpoint_recovers_from_last_saved_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshots = root / 'checkpoints/continuous'
            snapshots.mkdir(parents=True)
            policy = root / 'checkpoints/policy.pt'
            policy.write_bytes(b'bad')
            (snapshots / 'update_000000000003.pt').write_bytes(b'good')
            def inspect(path, expected_obs=717, expected_character=None):
                if Path(path).read_bytes() != b'good':
                    raise ValueError('Corrupt model')
                return {'total_updates': 3, 'bytes': 4}
            controller = supervisor.Supervisor(root=root)
            try:
                with patch.object(supervisor, 'checkpoint_info', side_effect=inspect):
                    self.assertEqual(controller.inspect_checkpoint(recover=True)['total_updates'], 3)
                self.assertEqual(policy.read_bytes(), b'good')
                self.assertEqual((root / 'checkpoints/policy_initial_before_continuous.pt').read_bytes(), b'good')
            finally:
                for handler in list(controller.logger.handlers):
                    handler.close()
                    controller.logger.removeHandler(handler)

    def test_cleanup_rejects_paths_outside_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            root.mkdir()
            outside = Path(directory) / 'other.pt'
            outside.write_bytes(b'keep')
            with self.assertRaises(ValueError):
                supervisor.prune_files([outside], 0, root)
            self.assertTrue(outside.exists())


if __name__ == '__main__':
    unittest.main()
