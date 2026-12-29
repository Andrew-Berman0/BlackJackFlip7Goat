# Flip7GOAT

An offline-first **Blackjack-style Flip 7** Reinforcement Learning strategy assistant & live 94-card counter that runs 100% locally on a phone's CPU with no backend server.

## Rules Modeled (Blackjack-Style Flip 7)

- **Deck:** Standard 94-card Flip 7 deck (22 types: `0`–`12`, `+2`..`+10`, `x2`, `Freeze`, `Flip Three`, `Second Chance`). Discards reshuffle automatically when the draw pile empties while table cards stay in front of players.
- **Dealer & Turn Order:** Dealer rotates clockwise each round; dealing and turns start with the player to the dealer's left and end with the dealer going **last**.
- **Initial Deal:** Players are dealt individually until they receive a Number card (or bust / hit Flip 7). Modifiers & `Second Chance` keep dealing; dealt `Freeze` cards wait until that player's turn; dealt `Flip Three` is self-only bad luck (3 more draws, resetting to 3 on another `Flip Three`, stopping on Bust or Flip 7).
- **Sequential Blackjack Turns:** Each player finishes their entire turn (`Hit` until `Stay`, `Bust`, or `Flip 7`) before play moves to the next seat.
- **`Flip Three`:** Always self-only (3 draws, resets to 3 on another `Flip Three`, stops immediately on Bust or Flip 7).
- **`Second Chance`:** Stackable protection (holding $N$ shields protects against $N$ duplicate numbers; each save discards one `Second Chance` + the duplicate number).
- **`Flip 7`:** Reaching 7 unique numbers locks in `+15` bonus and ends *your* turn while remaining players still take their turns.
- **`Freeze`:** Free action on your turn targeting any active player who hasn't gone yet (they bank their initial-deal cards and skip their turn). If nobody is waiting (e.g., Dealer going last), the `Freeze` is discarded with no effect.

## Architecture

1. **Python Simulator & Gymnasium Env (`flip7/`, `flip7_env.py`):** 2–8 players, configurable target scores (`200`, `300`, `500`), starting handicaps, 97-float observation vector (deck counts, tableau, exact 1-step EV, Flip Three probability, turn position, and 7 opponent slots with waiting/locked flags), `Discrete(9)` masked action space (`Hit`, `Stay`, `Freeze_Opp_1..7`).
2. **Training Pipeline (`train.py`):** Asymmetric `MaskablePPO` (`actor=[256, 128]`, `critic=[512, 256]` discarded on export, `gamma=0.995`), win-rate gated self-play pool + scripted heuristic bots, shaping annealing, and linear LR decay.
3. **Exporter & Parity Tests (`export_weights.py`):** Exports Actor weights to `web/public/weights.json` and verifies bit-exact Python ↔ TypeScript inference via `web/src/inference/parity.test.ts`.
4. **Offline Mobile PWA (`web/`):** React + TypeScript + Vite + `vite-plugin-pwa` with Workbox Service Worker caching, Blackjack deal/turn flow, live Bust % / Hit EV / Flip3 %, and cross-platform PWA haptics.

## Quick Start

```bash
# Python tests
.venv/bin/python -m pytest -v

# Train model (2.5M steps ~4-5 min on Apple Silicon CPU)
.venv/bin/python train.py --timesteps 2500000

# PWA parity tests, dev server, and offline production build
cd web
npm test
npm run dev
npm run build
```

## License

[MIT](LICENSE)
