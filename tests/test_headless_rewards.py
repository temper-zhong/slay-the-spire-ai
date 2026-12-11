import unittest

import numpy as np

from headless_rewards import baseline, v2


class HeadlessRewardsTests(unittest.TestCase):
    def test_v2_combat_floor_and_terminal_rewards(self):
        before = np.array([[50, 80, 0, 25, 1, 0, 0, 1, room] for room in (5, 4, 7, 5, 7, 5)])
        before[-1, 7] = 0
        after = before.copy()
        after[:, 0] = [40, 40, 40, 0, 40, 60]
        after[0, 3] += 1
        after[1:, 7] = 0
        terminal = np.array([False, False, False, True, True, False])
        won = np.array([False, False, False, False, True, False])
        np.testing.assert_allclose(v2(before, after, terminal, won, elite_room=4, boss_room=7),
                                   [0.3, 2.5, 5.5, -7.5, 75.0, 0.0])

    def test_baseline_rewards_and_nonterminal_cut(self):
        before = np.array([[50, 80, 0, 16, 1, 0, 0, 1, 7]] * 3)
        after = np.array([[80, 80, 0, 17, 2, 0, 0, 0, 8],
                          [0, 80, 0, 16, 1, 0, 0, 0, 7],
                          [50, 80, 0, 16, 1, 0, 0, 1, 7]])
        terminal = np.array([False, True, False])
        won = np.zeros(3, dtype=bool)
        np.testing.assert_allclose(baseline(before, after, terminal, won), [3.198, -7.252, -0.002])
