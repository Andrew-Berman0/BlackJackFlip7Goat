# Flip 7 AI Assistant — Architecture & Implementation Spec

## 1. Project Overview

Build a local, offline-first **Flip 7** strategy assistant that runs directly on a phone's CPU with no backend server.

* **Training (Desktop / Python):** Train a **MaskablePPO** Reinforcement Learning agent (using a small MLP) via self-play and scripted opponents in a custom Python Gymnasium environment.
* **Inference (Mobile / Offline PWA):** Export only the trained Actor MLP's weights to a lightweight `weights.json` (\~100 KB) and run the forward pass in pure TypeScript inside a React Progressive Web App (PWA) cached via a Service Worker.

---

## 2. Game Rules & Simulator Requirements

The Python simulator must accurately model Flip 7 with the following deck and rules:

### Deck Composition (94 Cards, 22 Distinct Types)

* **Number Cards (13 types):** `0` (1 copy), `1` (1 copy), `2` (2 copies), ..., `12` (12 copies).
* **Modifier Cards (6 types):** `+2`, `+4`, `+6`, `+8`, `+10`, `x2` (1 copy each).
* **Action Cards (3 types):** `Freeze`, `Flip Three`, `Second Chance` (3 copies each).

### Key Mechanics

* **Card Counting & Mid-Round Reshuffles:** The deck is **not** reshuffled between rounds. When the draw pile is exhausted (including mid-round or mid-`Flip Three`), shuffle the discard pile into a new draw pile while leaving all cards currently in front of players (active, stayed, or busted) on the table.
* **Variable Table Size:** Support **2 to 6 players**.
* **Variable Target Score:** Support configurable win thresholds (e.g., **200** or **500** points). A player wins by reaching/exceeding the target score and finishing that round with the highest total score.
* **Handicaps:** Support custom starting scores (e.g., `-200` handicap for a player).

---

## 3. RL Environment Design (Gymnasium)

### Observation Space (Flat Numeric Vector)

Represent the game state as a normalized 1D `float32` vector so a single MLP handles card counting, variable player counts, and variable target scores:

1. **Unseen Deck Counts (22 floats):**
   * Remaining unseen copies of each of the 22 card types, normalized by their starting count in a fresh deck (`rem[i] / max_count[i]`).
   * Automatically updates on mid-round reshuffles—no separate "reshuffled" flag needed.
2. **Current Player's Tableau (17 floats):**
   * `has_0` ... `has_12` (13 binary flags for number cards in hand).
   * `has_x2` (1 binary flag).
   * `flat_mod_sum` (normalized sum of `+2`..`+10` modifiers).
   * `has_second_chance` (1 binary flag).
   * `unique_num_count` (`0` to `7`, normalized by `7.0`).
3. **Derived Math Features (3 floats):**
   * `exact_bust_prob`: `sum(rem[c] for c in my_numbers) / cards_left_in_deck` (set to `0.0` if holding `Second Chance`).
   * `cards_left_in_deck`: normalized by `94.0`.
   * `current_round_points`: normalized by `100.0`.
4. **Game & Opponent Context (Max 5 Opponent Slots, Zero-Padded):**
   * `my_points_to_win`: `(target_score - my_total_score) / 500.0`.
   * **5 Opponent Slots** (always sorted by **highest total score first**, so Slot 1 is always the current leader). Each slot contains 6 features:
     * `seat_exists` (`1.0` if active seat in this game, `0.0` if padded empty seat)
     * `opp_points_to_win`: `(target_score - opp_total_score) / 500.0`
     * `opp_round_points`: normalized by `100.0`
     * `opp_unique_cards`: normalized by `7.0`
     * `opp_is_active_in_round` (`1.0` or `0.0`)
     * `opp_has_second_chance` (`1.0` or `0.0`)

### Action Space & Action Masking (Discrete(8))

Use `sb3-contrib`'s `MaskablePPO` with a boolean `action_masks()` method:

* `0`: `Hit`
* `1`: `Stay`
* `2`: `Target_Self`
* `3`–`7`: `Target_Opp_1` through `Target_Opp_5` (aligned with the sorted opponent slots)

**Masking Rules:**

* **Normal Turn:** Only `Hit` and `Stay` are `True`.
* **Action Card Drawn (`Freeze` / `Flip Three`):** Only legal active targets (`Target_Self` or active `Target_Opp_i` where `seat_exists == 1`) are `True`.
* **Empty/Inactive Seats:** Always masked to `False`.

---

## 4. Training Strategy (MaskablePPO)

### Model & Hyperparameters

* **Library:** `stable-baselines3` + `sb3-contrib` (`MaskablePPO`).
* **Policy Network:** Standard MLP (`MlpPolicy`) with 2–3 hidden layers of `128` or `256` units (`net_arch=[128, 128]`).
* **Discount Factor (`gamma`):** Fixed at **`0.995`**. Because a shorter 200-point game naturally has fewer steps $n$ than a 500-point game, $\gamma^n$ automatically weights early turns higher in shorter games without changing `gamma` dynamically.
* **Reward Function:**
  * Primary reward at game end: **`+1.0`** for winning the game, **`-1.0`** for losing.
  * Optional early-training shaping: tiny bonus for banking points (e.g., `+0.0005 * points_banked`) kept small enough not to override win-rate optimization.

### Opponent Pool & Self-Play

At the start of each episode, populate the other seats from a mixed pool:

* **70% Self-Play Snapshots:** Periodically save frozen copies of the training policy. When an opponent acts, construct the observation vector from *that opponent's perspective* and query the frozen MLP.
* **30% Scripted Heuristic Bots:** Include simple rule-based bots (Conservative: stay \~18–20 pts / 20% bust; Standard: stay \~23–24 pts / 25% bust; Greedy: push to 35–40% bust or chase Flip 7; Action cards target the highest-scoring active player) so the agent stays robust against human playstyles.

### Domain Randomization (in `env.reset()`)

To ensure the model generalizes to family game night settings without out-of-distribution inputs:

* Randomize `num_players` between `2` and `6`.
* Randomize `target_score` (e.g., `200`, `300`, `500`).
* **Handicap Randomization:**
  * **70% of games:** All players start at `0`.
  * **30% of games:** Assign random starting handicaps (e.g., between `-250` and `0`, or random mid-game scores between `-200` and `+300`) so `points_to_win` values $> 1.0$ are well-represented in training.

---

## 5. Model Export & Offline Mobile PWA

### Exporting Weights (Python → JSON)

Once training converges, discard the Critic network and export only the **Actor MLP** layers from PyTorch into a single `weights.json` file:

```json
{
  "activation": "tanh",
  "layers": [
    { "weight": [[...]], "bias": [...] },
    { "weight": [[...]], "bias": [...] },
    { "weight": [[...]], "bias": [...] }
  ]
}
```

*(A `72 → 128 → 128 → 8` MLP is \~26k parameters, roughly \~100 KB as JSON.)*

### Pure TypeScript Inference Engine

Implement a \~25-line zero-dependency forward pass in TypeScript:

1. Build the exact same normalized feature vector as the Python environment (including sorting opponent slots by highest score).
2. Run matrix multiplication + bias addition + activation (`Math.tanh` or `ReLU`) through the hidden layers, then linear output for the final layer (logits).
3. Apply the legal action mask (set illegal action logits to `-Infinity`).
4. Apply Softmax to display move probabilities (e.g., `Hit: 78% | Stay: 22%`) and highlight the recommended move.

### Offline PWA Deployment (No App Store / No Backend)

* Build a lightweight **React + TypeScript** UI (Vite + `vite-plugin-pwa`) for tracking cards played, player scores, handicaps, and target score.
* Configure the **Service Worker** to precache all static assets (`index.html`, JS/CSS bundles, and `weights.json`).
* Deploy static files to GitHub Pages, Cloudflare Pages, or Firebase Hosting.
* On iOS Safari: open the URL once, tap **Share → Add to Home Screen**. The app runs full-screen and 100% offline on the phone's CPU.

---

## 6. Suggested Implementation Milestones

1. **Milestone 1 — Core Simulator (`flip7_env.py`):** Implement the 94-card deck, mid-round reshuffles, action cards, Gymnasium interface, and unit tests verifying card counts and action masks.
2. **Milestone 2 — Training Pipeline (`train.py`):** Wire up `MaskablePPO`, heuristic bots, self-play snapshot pool, domain randomization (2–6 players, 200–500 target, handicaps), and evaluation logging.
3. **Milestone 3 — Weight Exporter (`export_weights.py`):** Extract Actor weights to `weights.json` and write a parity test confirming Python and TypeScript produce identical logits on sample states.
4. **Milestone 4 — Offline PWA (`web/`):** Build the mobile-first game-night tracker UI, integrate the TypeScript MLP runner, and configure `vite-plugin-pwa` for offline caching.