"""Pure Python Blackjack-style Flip 7 game engine with exact card counting & reshuffles.

Rules modeled:
- Dealer rotates clockwise each round; play & dealing start with the player to the dealer's
  left and end with the dealer going last.
- Initial deal (one player at a time): each player is dealt cards until they have at least
  one Number card (or bust / hit Flip 7). Modifiers & Second Chances keep dealing; a dealt
  Freeze is held until that player's turn; a dealt Flip Three forces 3 more draws (another
  Flip Three resets the counter to 3), stopping immediately on Bust or Flip 7 (if no number
  card was drawn after finishing Flip Three, keep dealing until a number card).
- Sequential Blackjack turns: Player 1 finishes their entire turn (Hit until Stay, Bust, or
  Flip 7), then Player 2, ..., Dealer last.
- Flip Three is always self-only (3 more draws, resetting to 3 on another Flip Three, stopping
  immediately on Bust or Flip 7).
- Second Chance cards stack (holding N protects against N duplicate number draws; each save
  discards one Second Chance and the duplicate number card).
- Flip 7 (7 unique number cards): immediately stops that player's turn with +15 bonus, while
  later players still get their turns.
- Freeze: free action on your turn (whether held from initial deal or drawn mid-turn) targeting
  any active player who hasn't gone yet (they bank their initial-deal cards and skip their
  turn). If no eligible player hasn't gone yet (e.g., Dealer going last), the Freeze is
  discarded with no effect and the player continues their turn.
- Mid-round reshuffle: whenever the draw pile runs out, the discard pile is reshuffled into a
  new draw pile while all cards currently on the table remain in front of players.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from flip7.cards import (
    ACTION_FREEZE_OPP_1,
    ACTION_HIT,
    ACTION_SKIP_FREEZE,
    ACTION_STAY,
    CARD_FLIP_THREE,
    CARD_FREEZE,
    CARD_SECOND_CHANCE,
    CARD_X2,
    DECK_SIZE,
    FLAT_MOD_VALUES,
    FLIP7_BONUS,
    FLIP7_TARGET_UNIQUE,
    MAX_COUNTS_ARR,
    MAX_FLAT_MOD_SUM,
    MAX_OPPONENTS,
    MAX_PLAYERS,
    MIN_PLAYERS,
    NUM_ACTIONS,
    NUM_CARD_TYPES,
    OBS_SIZE,
    build_fresh_deck,
    is_flat_modifier,
    is_number_card,
)


class PlayerStatus(IntEnum):
    WAITING = 0   # Initial deal done; waiting for their turn (eligible Freeze target)
    PLAYING = 1   # Currently taking their Blackjack turn
    STAYED = 2    # Voluntarily stayed (round points locked in)
    FROZEN = 3    # Frozen before their turn (initial-deal points locked in)
    FLIP7 = 4     # Hit 7 unique numbers (+15 bonus locked in)
    BUSTED = 5    # Busted (0 points this round)


class RoundPhase(IntEnum):
    TURN_LOOP = 0
    GAME_OVER = 1


@dataclass
class PlayerState:
    pid: int
    total_score: int = 0
    status: PlayerStatus = PlayerStatus.WAITING
    numbers: set[int] = field(default_factory=set)
    has_x2: bool = False
    flat_mod_sum: int = 0
    second_chance_count: int = 0
    # Freezes held from initial deal or drawn during Flip Three, waiting to be played on turn
    held_freezes: int = 0
    # All physical cards currently on the table in front of this player
    table_cards: list[int] = field(default_factory=list)

    def reset_for_round(self) -> list[int]:
        """Clear round state and return all cards that were on this player's table."""
        cards = self.table_cards
        self.table_cards = []
        self.status = PlayerStatus.WAITING
        self.numbers = set()
        self.has_x2 = False
        self.flat_mod_sum = 0
        self.second_chance_count = 0
        self.held_freezes = 0
        return cards

    def is_finished_safe(self) -> bool:
        return self.status in (PlayerStatus.STAYED, PlayerStatus.FROZEN, PlayerStatus.FLIP7)

    def round_points(self) -> int:
        """Compute current round points (0 if busted)."""
        if self.status == PlayerStatus.BUSTED:
            return 0
        num_sum = sum(self.numbers)
        if self.has_x2:
            num_sum *= 2
        bonus = FLIP7_BONUS if len(self.numbers) >= FLIP7_TARGET_UNIQUE else 0
        return num_sum + self.flat_mod_sum + bonus


class Flip7Engine:
    """Multi-player Blackjack-style Flip 7 simulator with exact 94-card conservation."""

    def __init__(
        self,
        num_players: int = 4,
        target_score: int = 200,
        starting_scores: Optional[list[int]] = None,
        seed: Optional[int] = None,
        max_rounds: int = 200,
    ) -> None:
        if not (MIN_PLAYERS <= num_players <= MAX_PLAYERS):
            raise ValueError(f"num_players must be in [{MIN_PLAYERS}, {MAX_PLAYERS}], got {num_players}")
        self.num_players = num_players
        self.target_score = int(target_score)
        self.max_rounds = max_rounds
        self.rng = np.random.default_rng(seed)

        self.players: list[PlayerState] = []
        self.draw_pile: list[int] = []
        self.discard_pile: list[int] = []
        self.in_flight_cards: list[int] = []  # Held freezes not yet placed on a target or discarded
        self.draw_counts: np.ndarray = np.zeros(NUM_CARD_TYPES, dtype=np.int32)

        self.phase: RoundPhase = RoundPhase.TURN_LOOP
        self.round_number: int = 0
        self.dealer_pid: int = 0
        self.turn_order: list[int] = []
        self.turn_index: int = 0
        self.pending_freeze: bool = False
        self.decision_pid: Optional[int] = None
        self.winner: Optional[int] = None
        self.last_round_deltas: list[int] = [0] * num_players

        self.reset(
            num_players=num_players,
            target_score=target_score,
            starting_scores=starting_scores,
        )

    def reset(
        self,
        num_players: Optional[int] = None,
        target_score: Optional[int] = None,
        starting_scores: Optional[list[int]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if num_players is not None:
            if not (MIN_PLAYERS <= num_players <= MAX_PLAYERS):
                raise ValueError(f"num_players must be in [{MIN_PLAYERS}, {MAX_PLAYERS}]")
            self.num_players = num_players
        if target_score is not None:
            self.target_score = int(target_score)

        if starting_scores is not None:
            if len(starting_scores) != self.num_players:
                raise ValueError("starting_scores length must match num_players")
            scores = [int(s) for s in starting_scores]
        else:
            scores = [0] * self.num_players

        self.players = [PlayerState(pid=i, total_score=scores[i]) for i in range(self.num_players)]
        self.draw_pile = build_fresh_deck()
        self.rng.shuffle(self.draw_pile)
        self.discard_pile = []
        self.in_flight_cards = []
        self._rebuild_draw_counts()

        self.round_number = 0
        self.dealer_pid = int(self.rng.integers(0, self.num_players))
        self.pending_freeze = False
        self.winner = None
        self.last_round_deltas = [0] * self.num_players
        self.phase = RoundPhase.TURN_LOOP

        self._start_new_round()
        self._advance_until_decision()

    # ------------------------------------------------------------------
    # Deck & reshuffle helpers
    # ------------------------------------------------------------------

    def _rebuild_draw_counts(self) -> None:
        self.draw_counts.fill(0)
        for c in self.draw_pile:
            self.draw_counts[c] += 1

    def _ensure_draw_pile_ready(self) -> bool:
        if self.draw_pile:
            return True
        if not self.discard_pile:
            return False
        self.draw_pile = self.discard_pile
        self.discard_pile = []
        self.rng.shuffle(self.draw_pile)
        self._rebuild_draw_counts()
        return True

    def _draw_card(self) -> Optional[int]:
        if not self._ensure_draw_pile_ready():
            return None
        card = self.draw_pile.pop()
        self.draw_counts[card] -= 1
        self._ensure_draw_pile_ready()
        return card

    # ------------------------------------------------------------------
    # Card application (self-only Flip Three with reset, stackable SC, held Freeze)
    # ------------------------------------------------------------------

    def _apply_single_card(self, player: PlayerState, card: int) -> str:
        """Apply one non-Flip-Three card to `player`. Returns 'ok', 'busted', or 'flip7'."""
        if is_number_card(card):
            if card in player.numbers:
                if player.second_chance_count > 0:
                    player.second_chance_count -= 1
                    player.table_cards.remove(CARD_SECOND_CHANCE)
                    self.discard_pile.append(CARD_SECOND_CHANCE)
                    self.discard_pile.append(card)
                    self._ensure_draw_pile_ready()
                    return "ok"
                player.table_cards.append(card)
                player.status = PlayerStatus.BUSTED
                return "busted"

            player.numbers.add(card)
            player.table_cards.append(card)
            if len(player.numbers) >= FLIP7_TARGET_UNIQUE:
                player.status = PlayerStatus.FLIP7
                return "flip7"
            return "ok"

        if is_flat_modifier(card):
            player.flat_mod_sum += FLAT_MOD_VALUES[card]
            player.table_cards.append(card)
            return "ok"

        if card == CARD_X2:
            player.has_x2 = True
            player.table_cards.append(card)
            return "ok"

        if card == CARD_SECOND_CHANCE:
            player.second_chance_count += 1
            player.table_cards.append(card)
            return "ok"

        if card == CARD_FREEZE:
            player.held_freezes += 1
            self.in_flight_cards.append(CARD_FREEZE)
            return "ok"

        raise ValueError(f"Unexpected card in _apply_single_card: {card}")

    def _resolve_flip_three(self, player: PlayerState) -> str:
        """Force `player` to draw 3 cards; another Flip Three resets remaining count to 3.

        Stops immediately on Bust or Flip 7 (or deck exhaustion).
        Returns 'ok', 'busted', 'flip7', or 'empty'.
        """
        remaining = 3
        while remaining > 0:
            card = self._draw_card()
            if card is None:
                return "empty"
            if card == CARD_FLIP_THREE:
                player.table_cards.append(CARD_FLIP_THREE)
                remaining = 3  # Reset to 3 more cards!
                continue
            remaining -= 1
            outcome = self._apply_single_card(player, card)
            if outcome in ("busted", "flip7"):
                return outcome
        return "ok"

    def _deal_card_to_player(self, player: PlayerState) -> str:
        """Draw 1 card for `player` and resolve Flip Three automatically if drawn."""
        card = self._draw_card()
        if card is None:
            return "empty"
        if card == CARD_FLIP_THREE:
            player.table_cards.append(CARD_FLIP_THREE)
            return self._resolve_flip_three(player)
        return self._apply_single_card(player, card)

    def _discard_held_freezes(self, player: PlayerState) -> None:
        while player.held_freezes > 0:
            player.held_freezes -= 1
            self.in_flight_cards.remove(CARD_FREEZE)
            self.discard_pile.append(CARD_FREEZE)
        self._ensure_draw_pile_ready()

    # ------------------------------------------------------------------
    # Round lifecycle (Blackjack deal -> sequential turns -> tally)
    # ------------------------------------------------------------------

    def _start_new_round(self) -> None:
        self.round_number += 1
        self.pending_freeze = False
        if self.in_flight_cards:
            self.discard_pile.extend(self.in_flight_cards)
            self.in_flight_cards.clear()
        for p in self.players:
            returned = p.reset_for_round()
            if returned:
                self.discard_pile.extend(returned)
        self._ensure_draw_pile_ready()

        # Turn order: person to dealer's left goes first, dealer goes last
        self.turn_order = [(self.dealer_pid + 1 + i) % self.num_players for i in range(self.num_players)]
        self.turn_index = 0

        # Initial deal: deal individually in turn_order until each player has a Number card
        # (or busts / hits Flip 7 / deck exhausts)
        for pid in self.turn_order:
            player = self.players[pid]
            while len(player.numbers) == 0 and player.status == PlayerStatus.WAITING:
                outcome = self._deal_card_to_player(player)
                if outcome in ("busted", "flip7", "empty"):
                    if outcome == "busted":
                        self._discard_held_freezes(player)
                    break

    def _finish_round(self) -> None:
        if self.in_flight_cards:
            self.discard_pile.extend(self.in_flight_cards)
            self.in_flight_cards.clear()
        self.pending_freeze = False

        deltas: list[int] = []
        for p in self.players:
            pts = p.round_points()
            p.total_score += pts
            deltas.append(pts)
            returned = p.reset_for_round()
            if returned:
                self.discard_pile.extend(returned)
        self.last_round_deltas = deltas

        scores = [p.total_score for p in self.players]
        max_score = max(scores)
        if max_score >= self.target_score:
            leaders = [pid for pid, s in enumerate(scores) if s == max_score]
            if len(leaders) == 1:
                self.winner = leaders[0]
                self.phase = RoundPhase.GAME_OVER
                self.decision_pid = None
                return

        if self.round_number >= self.max_rounds:
            leaders = [pid for pid, s in enumerate(scores) if s == max_score]
            self.winner = int(self.rng.choice(leaders))
            self.phase = RoundPhase.GAME_OVER
            self.decision_pid = None
            return

        # Dealer rotates to the person to the current dealer's left
        self.dealer_pid = (self.dealer_pid + 1) % self.num_players
        self._start_new_round()

    def _eligible_freeze_targets(self, actor_pid: int) -> list[int]:
        """Players strictly after `actor_pid` in turn_order who are still WAITING (not gone yet)."""
        actor_pos = self.turn_order.index(actor_pid)
        return [
            pid
            for pid in self.turn_order[actor_pos + 1 :]
            if self.players[pid].status == PlayerStatus.WAITING
        ]

    def _advance_until_decision(self) -> None:
        """Advance sequentially through players in turn_order until a decision is required."""
        while self.phase != RoundPhase.GAME_OVER:
            # All players done this round -> tally scores and start next round
            if self.turn_index >= self.num_players:
                self._finish_round()
                continue

            pid = self.turn_order[self.turn_index]
            player = self.players[pid]

            # If this player already busted or was frozen before their turn, skip
            if player.status in (PlayerStatus.BUSTED, PlayerStatus.FROZEN, PlayerStatus.STAYED):
                self._discard_held_freezes(player)
                self.turn_index += 1
                continue

            # If player hit Flip 7, they can't take more cards; let them resolve any Freeze
            # drawn before ending their turn (or discard if no eligible targets)
            if player.status == PlayerStatus.FLIP7:
                if player.held_freezes > 0:
                    if self._eligible_freeze_targets(pid):
                        self.pending_freeze = True
                        self.decision_pid = pid
                        return
                    self._discard_held_freezes(player)
                self.turn_index += 1
                continue

            # Start or continue this player's Blackjack turn
            if player.status == PlayerStatus.WAITING:
                player.status = PlayerStatus.PLAYING

            # If player holds any Freeze (from initial deal or just drawn), resolve it now
            if player.held_freezes > 0:
                if self._eligible_freeze_targets(pid):
                    self.pending_freeze = True
                    self.decision_pid = pid
                    return
                # No waiting opponents left (e.g. Dealer going last) -> Freeze is discarded/wasted
                self._discard_held_freezes(player)

            # Ready for normal Hit / Stay decision
            self.pending_freeze = False
            self.decision_pid = pid
            return

    # ------------------------------------------------------------------
    # Observation, opponent ordering, and action masking
    # ------------------------------------------------------------------

    def sorted_opponent_pids(self, perspective_pid: int) -> list[int]:
        """Return opponent PIDs sorted by highest total_score first (deterministic tie-break)."""
        opps = [p for p in self.players if p.pid != perspective_pid]
        opps.sort(key=lambda p: (-p.total_score, -p.round_points(), p.pid))
        return [p.pid for p in opps]

    def get_action_mask(self, perspective_pid: Optional[int] = None) -> np.ndarray:
        """Return boolean action mask of shape (10,) for the current decision."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if self.phase == RoundPhase.GAME_OVER:
            return mask

        pid = self.decision_pid if perspective_pid is None else perspective_pid
        assert pid is not None

        if not self.pending_freeze:
            mask[ACTION_HIT] = True
            mask[ACTION_STAY] = True
            return mask

        # Optional Freeze: player may always choose to skip/forgo freezing anyone
        mask[ACTION_SKIP_FREEZE] = True
        eligible = set(self._eligible_freeze_targets(pid))
        opp_pids = self.sorted_opponent_pids(pid)
        for slot_idx, opp_pid in enumerate(opp_pids):
            if opp_pid in eligible:
                mask[ACTION_FREEZE_OPP_1 + slot_idx] = True
        return mask

    def get_observation(self, perspective_pid: Optional[int] = None) -> np.ndarray:
        """Build the normalized 101-float observation vector from `perspective_pid`'s view."""
        pid = self.decision_pid if perspective_pid is None else perspective_pid
        if pid is None:
            pid = 0
        obs = np.zeros(OBS_SIZE, dtype=np.float32)

        self._ensure_draw_pile_ready()
        rem = self.draw_counts.astype(np.float32)
        cards_left = float(len(self.draw_pile))

        # 1. Unseen deck counts (22 floats: 0..21)
        obs[0:22] = rem / MAX_COUNTS_ARR

        # 2. Current player's tableau (17 floats: 22..38)
        me = self.players[pid]
        for num in me.numbers:
            obs[22 + num] = 1.0
        obs[35] = 1.0 if me.has_x2 else 0.0
        obs[36] = float(me.flat_mod_sum) / float(MAX_FLAT_MOD_SUM)
        obs[37] = float(me.second_chance_count) / 3.0
        obs[38] = float(len(me.numbers)) / float(FLIP7_TARGET_UNIQUE)

        # 3. Derived math, Flip3 risk & Blackjack endgame features (11 floats: 39..49)
        round_pts = float(me.round_points())
        raw_dup_prob = (
            sum(float(self.draw_counts[num]) for num in me.numbers) / cards_left
            if cards_left > 0.0
            else 0.0
        )
        bust_prob = 0.0 if me.second_chance_count > 0 else raw_dup_prob

        expected_gain = 0.0
        if cards_left > 0.0:
            mult = 2.0 if me.has_x2 else 1.0
            flip7_trigger_bonus = float(FLIP7_BONUS) if len(me.numbers) == FLIP7_TARGET_UNIQUE - 1 else 0.0
            for n in range(13):
                if n not in me.numbers:
                    cnt = float(self.draw_counts[n])
                    if cnt > 0.0:
                        expected_gain += (cnt / cards_left) * (float(n) * mult + flip7_trigger_bonus)
            for mod_id, val in FLAT_MOD_VALUES.items():
                cnt = float(self.draw_counts[mod_id])
                if cnt > 0.0:
                    expected_gain += (cnt / cards_left) * float(val)
            if not me.has_x2:
                cnt_x2 = float(self.draw_counts[CARD_X2])
                if cnt_x2 > 0.0:
                    expected_gain += (cnt_x2 / cards_left) * float(sum(me.numbers))

        expected_ev = expected_gain - bust_prob * round_pts
        flip_three_prob = float(self.draw_counts[CARD_FLIP_THREE]) / cards_left if cards_left > 0.0 else 0.0

        # Effective bust probability accounting for drawing Flip Three (3 forced draws)
        q = min(1.0, raw_dup_prob + 0.035)
        if me.second_chance_count == 0:
            eff_bust_prob = raw_dup_prob + flip_three_prob * (1.0 - (1.0 - q) ** 3)
        elif me.second_chance_count == 1:
            eff_bust_prob = flip_three_prob * (3.0 * (q ** 2) * (1.0 - q) + (q ** 3))
        elif me.second_chance_count == 2:
            eff_bust_prob = flip_three_prob * (q ** 3)
        else:
            eff_bust_prob = 0.0
        eff_bust_prob = min(1.0, max(0.0, eff_bust_prob))

        my_pos = self.turn_order.index(pid) if pid in self.turn_order else 0
        my_turn_pos_norm = float(my_pos) / float(max(1, self.num_players - 1))

        # Blackjack endgame features across opponents
        opp_pids = self.sorted_opponent_pids(pid)
        eligible_set = set(self._eligible_freeze_targets(pid)) if pid in self.turn_order else set()
        my_proj = float(me.total_score) + round_pts
        best_opp_proj = max(
            (float(self.players[op].total_score + self.players[op].round_points()) for op in opp_pids),
            default=0.0,
        )
        lead_norm = max(-2.5, min(2.5, (my_proj - best_opp_proj) / 200.0))
        someone_locked_win = any(
            self.players[op].is_finished_safe()
            and (self.players[op].total_score + self.players[op].round_points() >= self.target_score)
            for op in opp_pids
        )
        waiting_frac = float(len(eligible_set)) / float(MAX_OPPONENTS)

        obs[39] = bust_prob
        obs[40] = cards_left / float(DECK_SIZE)
        obs[41] = round_pts / 100.0
        obs[42] = expected_gain / 25.0
        obs[43] = expected_ev / 25.0
        obs[44] = flip_three_prob
        obs[45] = eff_bust_prob
        obs[46] = my_turn_pos_norm
        obs[47] = lead_norm
        obs[48] = 1.0 if someone_locked_win else 0.0
        obs[49] = waiting_frac

        # 4. Decision & score context (2 floats: 50..51)
        obs[50] = 1.0 if (self.pending_freeze and self.decision_pid == pid) else 0.0
        obs[51] = float(self.target_score - me.total_score) / 500.0

        # 5. 7 Opponent slots x 7 features (49 floats: 52..100)
        for slot_idx in range(MAX_OPPONENTS):
            base = 52 + slot_idx * 7
            if slot_idx < len(opp_pids):
                opp = self.players[opp_pids[slot_idx]]
                obs[base + 0] = 1.0
                obs[base + 1] = float(self.target_score - opp.total_score) / 500.0
                obs[base + 2] = float(opp.round_points()) / 100.0
                obs[base + 3] = float(len(opp.numbers)) / float(FLIP7_TARGET_UNIQUE)
                obs[base + 4] = 1.0 if opp.pid in eligible_set else 0.0
                obs[base + 5] = 1.0 if opp.is_finished_safe() else 0.0
                obs[base + 6] = float(opp.second_chance_count) / 3.0

        return obs

    # ------------------------------------------------------------------
    # Applying actions
    # ------------------------------------------------------------------

    def step_action(self, action: int) -> None:
        if self.phase == RoundPhase.GAME_OVER:
            raise RuntimeError("Cannot step a finished game")
        pid = self.decision_pid
        assert pid is not None
        mask = self.get_action_mask(pid)
        if not (0 <= action < NUM_ACTIONS) or not mask[action]:
            raise ValueError(f"Illegal action {action} for pid {pid}; legal mask={mask.tolist()}")

        player = self.players[pid]

        if self.pending_freeze:
            self.pending_freeze = False
            player.held_freezes -= 1
            self.in_flight_cards.remove(CARD_FREEZE)

            if action == ACTION_SKIP_FREEZE:
                self.discard_pile.append(CARD_FREEZE)
                self._ensure_draw_pile_ready()
            else:
                slot_idx = action - ACTION_FREEZE_OPP_1
                target_pid = self.sorted_opponent_pids(pid)[slot_idx]
                target = self.players[target_pid]
                target.table_cards.append(CARD_FREEZE)
                target.status = PlayerStatus.FROZEN
                # Any Freeze held by the newly frozen target won't be played since their turn is skipped
                self._discard_held_freezes(target)
        else:
            if action == ACTION_STAY:
                player.status = PlayerStatus.STAYED
                self.turn_index += 1
            elif action == ACTION_HIT:
                outcome = self._deal_card_to_player(player)
                if outcome == "empty":
                    # Deck & discard completely empty: player safely keeps current cards
                    player.status = PlayerStatus.STAYED
                    self.turn_index += 1
                elif outcome == "busted":
                    self._discard_held_freezes(player)
                    self.turn_index += 1
                # On 'flip7' or 'ok', _advance_until_decision handles held freezes or turn advance

        self._advance_until_decision()

    def total_card_counts(self) -> np.ndarray:
        """Diagnostic helper: count every card across draw, discard, tables, and in-flight."""
        counts = np.zeros(NUM_CARD_TYPES, dtype=np.int32)
        for c in self.draw_pile:
            counts[c] += 1
        for c in self.discard_pile:
            counts[c] += 1
        for c in self.in_flight_cards:
            counts[c] += 1
        for p in self.players:
            for c in p.table_cards:
                counts[c] += 1
        return counts
