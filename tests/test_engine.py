"""Unit tests for the Blackjack-style Flip 7 game engine, rules, and 94-card conservation."""

from __future__ import annotations

import numpy as np
import pytest

from flip7.cards import (
    ACTION_FREEZE_OPP_1,
    ACTION_HIT,
    ACTION_SKIP_FREEZE,
    ACTION_STAY,
    CARD_FLIP_THREE,
    CARD_FREEZE,
    CARD_PLUS_2,
    CARD_PLUS_4,
    CARD_PLUS_10,
    CARD_SECOND_CHANCE,
    CARD_X2,
    DECK_SIZE,
    MAX_COUNTS,
    NUM_ACTIONS,
    OBS_SIZE,
    build_fresh_deck,
)
from flip7.engine import Flip7Engine, PlayerState, PlayerStatus, RoundPhase


def assert_card_conservation(engine: Flip7Engine) -> None:
    counts = engine.total_card_counts()
    assert int(counts.sum()) == DECK_SIZE
    np.testing.assert_array_equal(counts, np.asarray(MAX_COUNTS, dtype=np.int32))
    actual_draw = np.zeros_like(engine.draw_counts)
    for c in engine.draw_pile:
        actual_draw[c] += 1
    np.testing.assert_array_equal(engine.draw_counts, actual_draw)


def _setup_manual_round(engine: Flip7Engine, dealer_pid: int, stack_top: list[int]) -> None:
    """Reset round state manually with deterministic top-of-deck cards (last element drawn first)."""
    engine.phase = RoundPhase.TURN_LOOP
    engine.pending_freeze = False
    engine.in_flight_cards.clear()
    for p in engine.players:
        p.reset_for_round()
    engine.dealer_pid = dealer_pid
    engine.turn_order = [(dealer_pid + 1 + i) % engine.num_players for i in range(engine.num_players)]
    engine.turn_index = 0

    remaining = build_fresh_deck()
    for c in stack_top:
        remaining.remove(c)
    engine.draw_pile = remaining + stack_top
    engine.discard_pile = []
    engine._rebuild_draw_counts()


def test_fresh_deck_composition() -> None:
    deck = build_fresh_deck()
    assert len(deck) == 94
    assert deck.count(0) == 1
    for n in range(1, 13):
        assert deck.count(n) == n
    for m in range(13, 19):
        assert deck.count(m) == 1
    for a in (CARD_FREEZE, CARD_FLIP_THREE, CARD_SECOND_CHANCE):
        assert deck.count(a) == 3


def test_scoring_x2_flat_mods_and_flip7() -> None:
    p = PlayerState(pid=0, numbers={2, 5, 10}, has_x2=True, flat_mod_sum=12)
    assert p.round_points() == 46

    p7 = PlayerState(pid=0, numbers={0, 1, 2, 3, 4, 5, 6}, has_x2=True, flat_mod_sum=6)
    assert p7.round_points() == 63

    p7.status = PlayerStatus.BUSTED
    assert p7.round_points() == 0


def test_initial_deal_until_number_and_held_freeze_played_on_turn() -> None:
    engine = Flip7Engine(num_players=3, target_score=200, seed=1)
    # Dealer = P2 -> turn_order = [P0, P1, P2]
    # Deal sequence (popped from end):
    #   P0 gets Freeze (held!), +4 (keep dealing), 7 (number -> done!)
    #   P1 gets Second Chance (keep dealing), 9 (number -> done!)
    #   P2 (dealer) gets 5 (number -> done!)
    stack = [5, 9, CARD_SECOND_CHANCE, 7, CARD_PLUS_4, CARD_FREEZE]
    _setup_manual_round(engine, dealer_pid=2, stack_top=stack)
    engine.players[0].total_score = 10
    engine.players[1].total_score = 100  # Leader -> opp slot 0
    engine.players[2].total_score = 50   # Opp slot 1

    # Run initial deal
    for pid in engine.turn_order:
        player = engine.players[pid]
        while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
            engine._deal_card_to_player(player)
    engine._advance_until_decision()
    assert_card_conservation(engine)

    # All 3 players got their number cards; P0 now has pending Freeze on their turn!
    assert engine.players[0].numbers == {7}
    assert engine.players[0].flat_mod_sum == 4
    assert engine.players[1].numbers == {9}
    assert engine.players[1].second_chance_count == 1
    assert engine.players[2].numbers == {5}

    assert engine.decision_pid == 0
    assert engine.pending_freeze is True
    mask = engine.get_action_mask(0)
    # Skip Freeze (2) + waiting opponents P1 (slot 0 -> act 3) and P2 (slot 1 -> act 4) are legal
    assert mask.tolist() == [False, False, True, True, True, False, False, False, False, False]

    # P0 freezes P1 (slot 0): P1 keeps initial-deal 9 pts and skips turn; P0 keeps playing!
    engine.step_action(ACTION_FREEZE_OPP_1)
    assert_card_conservation(engine)
    assert engine.players[1].status == PlayerStatus.FROZEN
    assert engine.players[1].round_points() == 9
    assert engine.decision_pid == 0
    assert engine.pending_freeze is False
    assert engine.get_action_mask(0).tolist() == [True, True, False, False, False, False, False, False, False, False]

    # P0 stays -> skips frozen P1 -> now P2 (Dealer) goes!
    engine.step_action(ACTION_STAY)
    assert engine.decision_pid == 2
    obs_dealer = engine.get_observation(2)
    assert obs_dealer[46] == pytest.approx(1.0)  # Dealer is last (turn position = 1.0)


def test_skip_freeze_discards_freeze_and_keeps_waiting_opponents_active() -> None:
    engine = Flip7Engine(num_players=2, target_score=200, seed=10)
    # Dealer = P1 -> turn_order = [P0, P1]; P0 gets Freeze + 6, P1 gets 10
    stack = [10, 6, CARD_FREEZE]
    _setup_manual_round(engine, dealer_pid=1, stack_top=stack)
    for pid in engine.turn_order:
        player = engine.players[pid]
        while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
            engine._deal_card_to_player(player)
    engine._advance_until_decision()
    assert engine.decision_pid == 0 and engine.pending_freeze

    # P0 chooses to forgo freezing P1!
    engine.step_action(ACTION_SKIP_FREEZE)
    assert_card_conservation(engine)
    assert engine.players[1].status == PlayerStatus.WAITING
    assert CARD_FREEZE in engine.discard_pile
    assert engine.decision_pid == 0 and not engine.pending_freeze


def test_dealt_flip_three_resets_and_can_bust_on_deal() -> None:
    engine = Flip7Engine(num_players=2, target_score=200, seed=2)
    # Dealer = P1 -> turn_order = [P0, P1]
    # P0 gets Flip Three -> draws [8, Flip Three (RESET to 3!), +2, 8 (BUST on deal!)]
    # Then P1 gets 6 -> P0 is skipped and P1 immediately takes their turn!
    stack = [6, 8, CARD_PLUS_2, CARD_FLIP_THREE, 8, CARD_FLIP_THREE]
    _setup_manual_round(engine, dealer_pid=1, stack_top=stack)

    for pid in engine.turn_order:
        player = engine.players[pid]
        while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
            outcome = engine._deal_card_to_player(player)
            if outcome in ("busted", "flip7", "empty"):
                break
    engine._advance_until_decision()
    assert_card_conservation(engine)

    assert engine.players[0].status == PlayerStatus.BUSTED
    assert engine.players[0].round_points() == 0
    assert engine.players[1].numbers == {6}
    assert engine.decision_pid == 1


def test_stackable_second_chance_protects_twice() -> None:
    engine = Flip7Engine(num_players=2, target_score=200, seed=3)
    # Dealer = P1 -> turn_order = [P0, P1]
    # Initial deal: P0 gets [SC, SC, 10], P1 gets [4]
    # Then on P0's turn: P0 hits 10 (saved! SC=1), hits 10 (saved! SC=0), hits 10 (BUST!)
    stack = [10, 10, 10, 4, 10, CARD_SECOND_CHANCE, CARD_SECOND_CHANCE]
    _setup_manual_round(engine, dealer_pid=1, stack_top=stack)

    for pid in engine.turn_order:
        player = engine.players[pid]
        while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
            engine._deal_card_to_player(player)
    engine._advance_until_decision()
    assert_card_conservation(engine)

    assert engine.players[0].second_chance_count == 2
    assert engine.get_observation(0)[39] == pytest.approx(0.0)  # Bust prob 0 while protected

    # 1st duplicate 10 -> saved
    engine.step_action(ACTION_HIT)
    assert_card_conservation(engine)
    assert engine.players[0].second_chance_count == 1
    assert engine.decision_pid == 0

    # 2nd duplicate 10 -> saved
    engine.step_action(ACTION_HIT)
    assert_card_conservation(engine)
    assert engine.players[0].second_chance_count == 0
    assert engine.decision_pid == 0
    assert engine.get_observation(0)[39] > 0.0  # Now vulnerable!

    # 3rd duplicate 10 -> BUST! Moves to P1's turn!
    engine.step_action(ACTION_HIT)
    assert_card_conservation(engine)
    assert engine.players[0].status == PlayerStatus.BUSTED
    assert engine.decision_pid == 1


def test_dealer_freeze_is_wasted_and_flip7_lets_later_players_go() -> None:
    engine = Flip7Engine(num_players=2, target_score=200, seed=4)
    # Dealer = P1 -> turn_order = [P0, P1]
    # Initial deal: P0 gets 1, P1 (Dealer) gets Freeze + 5
    # P0 hits 2, 3, 4, 5, 6, 7 -> FLIP 7! (+15 bonus, P0 turn ends, P1 STILL gets their turn!)
    # When P1 starts their turn, P1's held Freeze has no waiting targets -> discarded, P1 plays!
    stack = [7, 6, 5, 4, 3, 2, 5, CARD_FREEZE, 1]
    _setup_manual_round(engine, dealer_pid=1, stack_top=stack)

    for pid in engine.turn_order:
        player = engine.players[pid]
        while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
            engine._deal_card_to_player(player)
    engine._advance_until_decision()
    assert_card_conservation(engine)

    for _ in range(6):
        assert engine.decision_pid == 0
        engine.step_action(ACTION_HIT)
    assert_card_conservation(engine)

    # P0 hit Flip 7 (sum 1..7 = 28 + 15 = 43), and P1 (Dealer) still gets their turn!
    assert engine.players[0].status == PlayerStatus.FLIP7
    assert engine.players[0].round_points() == 43
    assert engine.decision_pid == 1
    assert engine.pending_freeze is False  # Dealer's Freeze was cleanly discarded
    assert engine.players[1].held_freezes == 0
    assert CARD_FREEZE in engine.discard_pile


def test_mid_round_reshuffle_preserves_table_cards() -> None:
    engine = Flip7Engine(num_players=2, target_score=200, seed=5)
    _setup_manual_round(engine, dealer_pid=1, stack_top=[])
    engine.players[0].numbers = {3, 4}
    engine.players[0].table_cards = [3, 4]
    engine.players[0].status = PlayerStatus.PLAYING
    engine.players[1].numbers = {8}
    engine.players[1].table_cards = [8]
    engine.players[1].status = PlayerStatus.WAITING

    remaining = build_fresh_deck()
    for c in (3, 4, 8, CARD_PLUS_10):
        remaining.remove(c)
    engine.draw_pile = [CARD_PLUS_10]
    engine.discard_pile = remaining
    engine._rebuild_draw_counts()
    engine.decision_pid = 0
    assert_card_conservation(engine)

    engine.step_action(ACTION_HIT)
    assert_card_conservation(engine)
    assert engine.players[0].flat_mod_sum == 10
    assert len(engine.discard_pile) == 0
    assert len(engine.draw_pile) == 90
    assert engine.players[0].table_cards == [3, 4, CARD_PLUS_10]
    assert engine.players[1].table_cards == [8]


@pytest.mark.parametrize("num_players", [2, 3, 4, 5, 6, 7, 8])
def test_random_full_games_maintain_invariants(num_players: int) -> None:
    rng = np.random.default_rng(1000 + num_players)
    for game_idx in range(15):
        target = [200, 300, 500][game_idx % 3]
        engine = Flip7Engine(num_players=num_players, target_score=target, seed=game_idx * 17 + num_players)
        steps = 0
        while engine.phase != RoundPhase.GAME_OVER:
            assert_card_conservation(engine)
            pid = engine.decision_pid
            assert pid is not None
            obs = engine.get_observation(pid)
            assert obs.shape == (OBS_SIZE,)
            assert np.all(np.isfinite(obs))
            assert np.all(obs[0:22] >= -1e-6) and np.all(obs[0:22] <= 1.0 + 1e-6)
            assert 0.0 <= obs[39] <= 1.0 + 1e-6

            mask = engine.get_action_mask(pid)
            assert mask.shape == (NUM_ACTIONS,)
            legal = np.flatnonzero(mask)
            assert len(legal) > 0
            action = int(rng.choice(legal))
            engine.step_action(action)
            steps += 1
            assert steps < 5000

        assert_card_conservation(engine)
        assert engine.winner is not None
        assert 0 <= engine.winner < num_players
        if engine.round_number < engine.max_rounds:
            scores = [p.total_score for p in engine.players]
            assert scores[engine.winner] >= target
            assert scores.count(scores[engine.winner]) == 1
