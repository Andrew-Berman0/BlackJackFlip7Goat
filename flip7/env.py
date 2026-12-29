"""Gymnasium environment for training a Blackjack-style Flip 7 MaskablePPO agent."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from flip7.bots import Flip7Bot, default_heuristic_bots
from flip7.cards import MAX_PLAYERS, MIN_PLAYERS, NUM_ACTIONS, OBS_SIZE
from flip7.engine import Flip7Engine, RoundPhase


class Flip7Env(gym.Env):
    """Single-agent Gymnasium view of a 2-8 player Blackjack-style Flip 7 match."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        num_players_range: tuple[int, int] = (MIN_PLAYERS, MAX_PLAYERS),
        target_scores: Sequence[int] = (200, 300, 500),
        handicap_prob: float = 0.30,
        self_play_prob: float = 0.70,
        shaping_coef: float = 0.0004,
        heuristic_bots: Optional[Sequence[Flip7Bot]] = None,
        self_play_pool: Optional[list[Flip7Bot]] = None,
        fixed_starting_scores: Optional[list[int]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_players_range = num_players_range
        self.target_scores = tuple(int(s) for s in target_scores)
        self.handicap_prob = float(handicap_prob)
        self.self_play_prob = float(self_play_prob)
        self.shaping_coef = float(shaping_coef)
        self.heuristic_bots: list[Flip7Bot] = (
            list(heuristic_bots) if heuristic_bots is not None else default_heuristic_bots()
        )
        self.self_play_pool: list[Flip7Bot] = self_play_pool if self_play_pool is not None else []
        self.fixed_starting_scores = fixed_starting_scores

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(OBS_SIZE,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self._rng = np.random.default_rng(seed)
        self.engine = Flip7Engine(num_players=num_players_range[0], target_score=self.target_scores[0], seed=seed)
        self.agent_pid: int = 0
        self.seat_bots: dict[int, Flip7Bot] = {}
        self._last_agent_score: int = 0
        self._step_count: int = 0

    def set_self_play_pool(self, pool: Sequence[Flip7Bot]) -> None:
        self.self_play_pool = list(pool)

    def set_self_play_prob(self, prob: float) -> None:
        self.self_play_prob = float(np.clip(prob, 0.0, 1.0))

    def set_shaping_coef(self, coef: float) -> None:
        self.shaping_coef = float(coef)

    def _sample_opponent(self) -> Flip7Bot:
        use_self_play = bool(self.self_play_pool) and (self._rng.random() < self.self_play_prob)
        if use_self_play:
            idx = int(self._rng.integers(0, len(self.self_play_pool)))
            return self.self_play_pool[idx]
        idx = int(self._rng.integers(0, len(self.heuristic_bots)))
        return self.heuristic_bots[idx]

    def _sample_starting_scores(self, num_players: int, target_score: int) -> list[int]:
        if self.fixed_starting_scores is not None:
            return list(self.fixed_starting_scores)
        if self._rng.random() >= self.handicap_prob:
            return [0] * num_players
        if self._rng.random() < 0.5:
            return [int(self._rng.integers(-250, 1)) for _ in range(num_players)]
        hi = max(1, min(300, target_score - 30))
        return [int(self._rng.integers(-200, hi + 1)) for _ in range(num_players)]

    def _advance_opponents(self) -> None:
        while self.engine.phase != RoundPhase.GAME_OVER and self.engine.decision_pid != self.agent_pid:
            pid = self.engine.decision_pid
            assert pid is not None
            bot = self.seat_bots[pid]
            action = bot.select_action(self.engine, pid)
            self.engine.step_action(action)

    def action_masks(self) -> np.ndarray:
        if self.engine.phase == RoundPhase.GAME_OVER:
            mask = np.zeros(NUM_ACTIONS, dtype=bool)
            mask[0] = True
            return mask
        return self.engine.get_action_mask(self.agent_pid)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        if "num_players" in opts:
            num_players = int(opts["num_players"])
        else:
            lo, hi = self.num_players_range
            num_players = int(self._rng.integers(lo, hi + 1))

        if "target_score" in opts:
            target_score = int(opts["target_score"])
        else:
            target_score = int(self.target_scores[int(self._rng.integers(0, len(self.target_scores)))])

        if "starting_scores" in opts:
            starting_scores = [int(s) for s in opts["starting_scores"]]
        else:
            starting_scores = self._sample_starting_scores(num_players, target_score)

        self.agent_pid = int(opts.get("agent_pid", self._rng.integers(0, num_players)))
        self.seat_bots = {
            pid: self._sample_opponent() for pid in range(num_players) if pid != self.agent_pid
        }

        engine_seed = int(self._rng.integers(0, 2**31 - 1))
        self.engine.reset(
            num_players=num_players,
            target_score=target_score,
            starting_scores=starting_scores,
            seed=engine_seed,
        )
        self._last_agent_score = self.engine.players[self.agent_pid].total_score
        self._step_count = 0

        self._advance_opponents()
        retries = 0
        while self.engine.phase == RoundPhase.GAME_OVER and "starting_scores" not in opts and retries < 5:
            retries += 1
            starting_scores = self._sample_starting_scores(num_players, target_score)
            engine_seed = int(self._rng.integers(0, 2**31 - 1))
            self.engine.reset(
                num_players=num_players,
                target_score=target_score,
                starting_scores=starting_scores,
                seed=engine_seed,
            )
            self._last_agent_score = self.engine.players[self.agent_pid].total_score
            self._advance_opponents()

        obs = self.engine.get_observation(self.agent_pid)
        info = {
            "num_players": num_players,
            "target_score": target_score,
            "agent_pid": self.agent_pid,
            "opponents": [b.name for b in self.seat_bots.values()],
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        reward = 0.0

        if self.engine.phase != RoundPhase.GAME_OVER:
            self.engine.step_action(int(action))
            self._advance_opponents()

        new_score = self.engine.players[self.agent_pid].total_score
        score_delta = new_score - self._last_agent_score
        self._last_agent_score = new_score
        if score_delta > 0 and self.shaping_coef != 0.0:
            reward += self.shaping_coef * float(score_delta)

        terminated = self.engine.phase == RoundPhase.GAME_OVER
        truncated = False
        info: dict[str, Any] = {}

        if terminated:
            won = self.engine.winner == self.agent_pid
            reward += 1.0 if won else -1.0
            info["won"] = won
            info["final_score"] = new_score
            info["rounds"] = self.engine.round_number
            info["num_players"] = self.engine.num_players
            info["target_score"] = self.engine.target_score

        obs = self.engine.get_observation(self.agent_pid)
        return obs, float(reward), terminated, truncated, info
