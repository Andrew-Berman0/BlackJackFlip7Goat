"""Unit tests for the Blackjack-style Flip7Env Gymnasium wrapper."""

from __future__ import annotations

import numpy as np

from flip7.cards import NUM_ACTIONS, OBS_SIZE
from flip7.env import Flip7Env


def test_env_reset_step_and_action_masks() -> None:
    env = Flip7Env(seed=123)
    seen_players = set()
    seen_targets = set()
    saw_handicap = False

    rng = np.random.default_rng(7)
    for ep in range(30):
        obs, info = env.reset(seed=ep + 1)
        assert obs.shape == (OBS_SIZE,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))

        seen_players.add(info["num_players"])
        seen_targets.add(info["target_score"])
        if any(p.total_score != 0 for p in env.engine.players):
            saw_handicap = True

        done = False
        steps = 0
        total_reward = 0.0
        while not done:
            mask = env.action_masks()
            assert mask.shape == (NUM_ACTIONS,)
            assert mask.dtype == bool
            legal = np.flatnonzero(mask)
            assert len(legal) > 0
            action = int(rng.choice(legal))
            obs, reward, terminated, truncated, step_info = env.step(action)
            assert obs.shape == (OBS_SIZE,)
            assert np.all(np.isfinite(obs))
            total_reward += reward
            done = terminated or truncated
            steps += 1
            assert steps < 3000

        assert "won" in step_info
        if step_info["won"]:
            assert total_reward >= 0.99
        else:
            assert total_reward <= -0.5

    assert len(seen_players) >= 4
    assert len(seen_targets) == 3
    assert saw_handicap


def test_handicap_and_eight_player_slots() -> None:
    env = Flip7Env(seed=99)
    obs, info = env.reset(
        options={
            "num_players": 8,
            "target_score": 500,
            "starting_scores": [-200, 10, 20, 30, 40, 50, 60, 70],
            "agent_pid": 0,
        }
    )
    assert info["num_players"] == 8
    assert obs.shape == (OBS_SIZE,)
    # my_points_to_win = (500 - (-200)) / 500 = 1.4
    assert np.isclose(obs[51], 1.4, atol=1e-5)
    # All 7 opponent slots populated, sorted descending by total_score
    for slot in range(7):
        base = 52 + slot * 7
        assert obs[base] == 1.0
    # Slot 0 is player 7 (+70) -> (500-70)/500 = 0.86; Slot 6 is player 1 (+10) -> 0.98
    assert np.isclose(obs[52 + 1], (500 - 70) / 500.0, atol=1e-5)
    assert np.isclose(obs[52 + 6 * 7 + 1], (500 - 10) / 500.0, atol=1e-5)
