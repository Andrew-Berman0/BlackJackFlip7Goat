"""Card definitions and constants for Blackjack-style Flip 7 (94-card deck, 22 distinct types)."""

from __future__ import annotations

import numpy as np

# 22 distinct card types:
#   0..12 : Number cards 0..12
#   13..17: Flat modifiers +2, +4, +6, +8, +10
#   18    : x2 multiplier
#   19    : Freeze
#   20    : Flip Three
#   21    : Second Chance
NUM_CARD_TYPES = 22
DECK_SIZE = 94

CARD_PLUS_2 = 13
CARD_PLUS_4 = 14
CARD_PLUS_6 = 15
CARD_PLUS_8 = 16
CARD_PLUS_10 = 17
CARD_X2 = 18
CARD_FREEZE = 19
CARD_FLIP_THREE = 20
CARD_SECOND_CHANCE = 21

CARD_NAMES: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "+2",
    "+4",
    "+6",
    "+8",
    "+10",
    "x2",
    "Freeze",
    "Flip Three",
    "Second Chance",
)

# Starting copy counts in a fresh 94-card deck
MAX_COUNTS: tuple[int, ...] = (
    1,   # 0
    1,   # 1
    2,   # 2
    3,   # 3
    4,   # 4
    5,   # 5
    6,   # 6
    7,   # 7
    8,   # 8
    9,   # 9
    10,  # 10
    11,  # 11
    12,  # 12
    1,   # +2
    1,   # +4
    1,   # +6
    1,   # +8
    1,   # +10
    1,   # x2
    3,   # Freeze
    3,   # Flip Three
    3,   # Second Chance
)

MAX_COUNTS_ARR = np.asarray(MAX_COUNTS, dtype=np.float32)

assert len(CARD_NAMES) == NUM_CARD_TYPES
assert len(MAX_COUNTS) == NUM_CARD_TYPES
assert sum(MAX_COUNTS) == DECK_SIZE

FLAT_MOD_VALUES: dict[int, int] = {
    CARD_PLUS_2: 2,
    CARD_PLUS_4: 4,
    CARD_PLUS_6: 6,
    CARD_PLUS_8: 8,
    CARD_PLUS_10: 10,
}

MAX_FLAT_MOD_SUM = sum(FLAT_MOD_VALUES.values())  # 30
FLIP7_BONUS = 15
FLIP7_TARGET_UNIQUE = 7

# Discrete(10) action space for Blackjack-style Flip 7 (2-8 players -> up to 7 opponents):
#   0     : HIT
#   1     : STAY
#   2     : SKIP_FREEZE (forgo freezing anyone; Freeze is discarded)
#   3..9  : FREEZE_OPP_1 .. FREEZE_OPP_7 (aligned with sorted opponent slots)
ACTION_HIT = 0
ACTION_STAY = 1
ACTION_SKIP_FREEZE = 2
ACTION_FREEZE_OPP_1 = 3
ACTION_FREEZE_OPP_2 = 4
ACTION_FREEZE_OPP_3 = 5
ACTION_FREEZE_OPP_4 = 6
ACTION_FREEZE_OPP_5 = 7
ACTION_FREEZE_OPP_6 = 8
ACTION_FREEZE_OPP_7 = 9
NUM_ACTIONS = 10

MAX_OPPONENTS = 7
MIN_PLAYERS = 2
MAX_PLAYERS = 8

# Observation vector layout (101 float32s):
#   [0..21]   Unseen deck counts normalized by MAX_COUNTS (22)
#   [22..38]  Current player's tableau (17):
#             has_0..has_12 (13), has_x2 (1), flat_mod_sum/30 (1),
#             second_chance_count/3 (1), unique_num_count/7 (1)
#   [39..49]  Derived math, Flip3 risk & Blackjack endgame features (11):
#             exact_bust_prob, cards_left/94, current_round_points/100,
#             expected_hit_gain/25, expected_hit_ev/25,
#             flip_three_prob, effective_bust_prob (incl. Flip 3 risk),
#             my_turn_position (0=first, 1=dealer/last),
#             my_lead_over_best_projected_opp/200 (clipped [-2.5, 2.5]),
#             someone_already_at_target (1.0 if a finished opp >= target_score),
#             waiting_opponents_frac (num_waiting_opps / 7)
#   [50..51]  Decision & score context (2):
#             pending_freeze (1.0 when choosing Freeze target or Skip),
#             my_points_to_win: (target_score - my_total_score) / 500
#   [52..100] 7 Opponent slots x 7 features (49):
#             seat_exists, opp_points_to_win, opp_round_points/100,
#             opp_unique_cards/7, opp_has_yet_to_go (eligible Freeze target),
#             opp_finished_safe (round points locked in),
#             opp_second_chance_count/3
OBS_SIZE = 22 + 17 + 11 + 2 + (MAX_OPPONENTS * 7)  # 101


def is_number_card(card_id: int) -> bool:
    return 0 <= card_id <= 12


def is_flat_modifier(card_id: int) -> bool:
    return CARD_PLUS_2 <= card_id <= CARD_PLUS_10


def is_action_card(card_id: int) -> bool:
    return card_id >= CARD_FREEZE


def build_fresh_deck() -> list[int]:
    """Return an unshuffled list of all 94 card IDs."""
    deck: list[int] = []
    for card_id, count in enumerate(MAX_COUNTS):
        deck.extend([card_id] * count)
    return deck
