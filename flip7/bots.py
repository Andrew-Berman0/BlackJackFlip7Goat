"""Scripted heuristic opponents and frozen policy wrappers for Blackjack-style Flip 7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from flip7.cards import (
    ACTION_FREEZE_OPP_1,
    ACTION_HIT,
    ACTION_SKIP_FREEZE,
    ACTION_STAY,
)
from flip7.engine import Flip7Engine, PlayerStatus


class Flip7Bot(Protocol):
    name: str

    def select_action(self, engine: Flip7Engine, pid: int) -> int: ...


@dataclass
class HeuristicBot:
    """Rule-based opponent adapted for Blackjack-style sequential Flip 7."""

    name: str
    points_threshold: float
    bust_prob_threshold: float
    chase_flip7_at: int = 6

    def select_action(self, engine: Flip7Engine, pid: int) -> int:
        mask = engine.get_action_mask(pid)
        me = engine.players[pid]

        if not engine.pending_freeze:
            if me.second_chance_count > 0:
                return ACTION_HIT

            round_pts = me.round_points()
            if round_pts == 0:
                return ACTION_HIT

            # Endgame awareness: if we're going last (or nobody left can beat us) and staying wins, stay!
            my_projected = me.total_score + round_pts
            waiting_others = [
                p for p in engine.players if p.pid != pid and p.status == PlayerStatus.WAITING
            ]
            max_locked_other = max(
                (p.total_score + p.round_points() for p in engine.players if p.pid != pid),
                default=-10**9,
            )
            if my_projected >= engine.target_score:
                if not waiting_others and my_projected > max_locked_other:
                    return ACTION_STAY
                if my_projected > max_locked_other + 35:
                    return ACTION_STAY

            # If someone already locked in a winning score >= target_score, we MUST push past them!
            if max_locked_other >= engine.target_score and my_projected <= max_locked_other:
                return ACTION_HIT

            cards_left = len(engine.draw_pile)
            bust_prob = (
                sum(int(engine.draw_counts[n]) for n in me.numbers) / cards_left
                if cards_left > 0
                else 0.0
            )

            if len(me.numbers) >= self.chase_flip7_at and bust_prob < min(0.55, self.bust_prob_threshold + 0.15):
                return ACTION_HIT

            if round_pts >= self.points_threshold or bust_prob >= self.bust_prob_threshold:
                return ACTION_STAY
            return ACTION_HIT

        # Pending Freeze: target the most dangerous waiting opponent
        # (high total_score, low current initial-deal points to trap them low, or holding Second Chance)
        opp_pids = engine.sorted_opponent_pids(pid)
        best_action = None
        best_priority = (-10**9, -10**9)
        for slot_idx, opp_pid in enumerate(opp_pids):
            act = ACTION_FREEZE_OPP_1 + slot_idx
            if mask[act]:
                opp = engine.players[opp_pid]
                # High total score + bonus for neutralizing Second Chance - penalty if they already hold huge deal points
                priority = (
                    opp.total_score + opp.second_chance_count * 25 - opp.round_points(),
                    opp.total_score,
                )
                if priority > best_priority:
                    best_priority = priority
                    best_action = act
        if best_action is not None:
            # If the best target already has a huge initial-deal score (e.g. from Flip Three), skip freezing them!
            target_opp = engine.players[opp_pids[best_action - ACTION_FREEZE_OPP_1]]
            if target_opp.round_points() >= 30 and target_opp.second_chance_count == 0 and mask[ACTION_SKIP_FREEZE]:
                return ACTION_SKIP_FREEZE
            return best_action

        legal = np.flatnonzero(mask)
        return int(legal[0])


def make_conservative_bot() -> HeuristicBot:
    return HeuristicBot(name="conservative", points_threshold=19.0, bust_prob_threshold=0.20, chase_flip7_at=7)


def make_standard_bot() -> HeuristicBot:
    return HeuristicBot(name="standard", points_threshold=24.0, bust_prob_threshold=0.25, chase_flip7_at=6)


def make_greedy_bot() -> HeuristicBot:
    return HeuristicBot(name="greedy", points_threshold=34.0, bust_prob_threshold=0.38, chase_flip7_at=5)


def default_heuristic_bots() -> list[HeuristicBot]:
    return [make_conservative_bot(), make_standard_bot(), make_greedy_bot()]


class NumpyMLPPolicyBot:
    """Fast pure-NumPy inference wrapper for frozen self-play snapshots."""

    def __init__(
        self,
        layers: list[tuple[np.ndarray, np.ndarray]],
        activation: str = "tanh",
        deterministic: bool = False,
        name: str = "self_play_snapshot",
        seed: int | None = None,
    ) -> None:
        self.layers = layers
        self.activation = activation
        self.deterministic = deterministic
        self.name = name
        self.rng = np.random.default_rng(seed)

    def forward_logits(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float32, copy=False)
        for idx, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if idx < len(self.layers) - 1:
                if self.activation == "tanh":
                    x = np.tanh(x)
                elif self.activation == "relu":
                    x = np.maximum(x, 0.0)
                else:
                    raise ValueError(f"Unsupported activation: {self.activation}")
        return x

    def select_action(self, engine: Flip7Engine, pid: int) -> int:
        obs = engine.get_observation(pid)
        mask = engine.get_action_mask(pid)
        logits = self.forward_logits(obs)
        masked_logits = np.where(mask, logits, -1e9)
        if self.deterministic:
            return int(np.argmax(masked_logits))
        shifted = masked_logits - np.max(masked_logits)
        probs = np.exp(shifted) * mask.astype(np.float64)
        total = probs.sum()
        if total <= 0.0 or not np.isfinite(total):
            legal = np.flatnonzero(mask)
            return int(self.rng.choice(legal))
        probs /= total
        return int(self.rng.choice(len(probs), p=probs))
