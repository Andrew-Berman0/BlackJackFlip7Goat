"""Export a trained MaskablePPO Actor MLP to lightweight JSON for pure-TS inference.

Also provides a pure-NumPy forward pass and parity fixture generator for cross-language
(Python <-> TypeScript) verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO

from flip7.bots import NumpyMLPPolicyBot
from flip7.cards import NUM_ACTIONS, OBS_SIZE
from flip7.engine import Flip7Engine, RoundPhase


def _detect_activation_name(module: nn.Module) -> str:
    for child in module.modules():
        if isinstance(child, nn.Tanh):
            return "tanh"
        if isinstance(child, nn.ReLU):
            return "relu"
    return "tanh"


def extract_actor_layers_numpy(model: MaskablePPO) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Extract Actor MLP (weight, bias) pairs and activation name from a MaskablePPO model."""
    policy = model.policy
    policy_net = policy.mlp_extractor.policy_net
    activation = _detect_activation_name(policy_net)

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for layer in policy_net:
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            layers.append((w, b))

    # Final linear action head (no activation)
    action_net = policy.action_net
    if not isinstance(action_net, nn.Linear):
        raise TypeError(f"Expected nn.Linear action_net, got {type(action_net)}")
    w_out = action_net.weight.detach().cpu().numpy().astype(np.float32)
    b_out = action_net.bias.detach().cpu().numpy().astype(np.float32)
    layers.append((w_out, b_out))
    return layers, activation


def export_model_to_dict(
    model: MaskablePPO,
    decimals: int = 6,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Actor MLP weights into the JSON schema expected by the TypeScript runner."""
    layers, activation = extract_actor_layers_numpy(model)

    def _round_list(arr: np.ndarray) -> list[Any]:
        if decimals is not None:
            arr = np.round(arr.astype(np.float64), decimals)
        return arr.tolist()

    payload: dict[str, Any] = {
        "version": 1,
        "obs_size": OBS_SIZE,
        "num_actions": NUM_ACTIONS,
        "activation": activation,
        "layers": [
            {
                "weight": _round_list(w),
                "bias": _round_list(b),
            }
            for w, b in layers
        ],
    }
    if metadata:
        payload["metadata"] = metadata
    return payload


def export_model_to_json(
    model: MaskablePPO,
    output_path: str | Path,
    decimals: int = 6,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write Actor MLP weights to `output_path` as compact JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = export_model_to_dict(model, decimals=decimals, metadata=metadata)
    # Compact JSON separators minimize bundle/cache footprint (~100-220 KB)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out


def load_weights_bot(weights_path: str | Path, deterministic: bool = True) -> NumpyMLPPolicyBot:
    """Load an exported weights.json into a pure-NumPy policy bot."""
    data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
    layers = [
        (np.asarray(layer["weight"], dtype=np.float32), np.asarray(layer["bias"], dtype=np.float32))
        for layer in data["layers"]
    ]
    return NumpyMLPPolicyBot(
        layers=layers,
        activation=data["activation"],
        deterministic=deterministic,
        name="exported_json_policy",
    )


def generate_parity_fixtures(
    weights_path: str | Path,
    output_path: str | Path,
    num_samples: int = 24,
    seed: int = 2026,
) -> Path:
    """Generate sample game states, observations, masks, logits, and probabilities for TS parity testing."""
    bot = load_weights_bot(weights_path, deterministic=True)
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []

    configs = [
        (2, 200, [0, 0]),
        (4, 200, [0, 0, 0, 0]),
        (6, 300, [150, 180, 90, 0, -40, 210]),
        (8, 500, [-200, 0, 120, 45, -50, 310, 80, -100]),
    ]

    for cfg_idx, (n_players, target, start_scores) in enumerate(configs):
        engine = Flip7Engine(
            num_players=n_players,
            target_score=target,
            starting_scores=start_scores,
            seed=seed + cfg_idx * 101,
        )
        step_i = 0
        collected_for_cfg = 0
        while engine.phase != RoundPhase.GAME_OVER and collected_for_cfg < (num_samples // len(configs)):
            pid = engine.decision_pid
            assert pid is not None
            should_capture = engine.pending_freeze or (step_i % 5 == 0)
            if should_capture:
                obs = engine.get_observation(pid)
                mask = engine.get_action_mask(pid)
                logits = bot.forward_logits(obs)
                masked_logits = np.where(mask, logits, -np.inf)
                max_l = float(np.max(masked_logits))
                exps = np.where(mask, np.exp(masked_logits - max_l), 0.0)
                probs = exps / float(np.sum(exps))

                samples.append(
                    {
                        "state": {
                            "targetScore": engine.target_score,
                            "perspectivePid": pid,
                            "turnOrder": list(engine.turn_order),
                            "pendingFreeze": bool(engine.pending_freeze),
                            "drawCounts": engine.draw_counts.tolist(),
                            "players": [
                                {
                                    "id": p.pid,
                                    "totalScore": p.total_score,
                                    "status": p.status.name.lower(),
                                    "numbers": sorted(p.numbers),
                                    "hasX2": p.has_x2,
                                    "flatModSum": p.flat_mod_sum,
                                    "secondChanceCount": p.second_chance_count,
                                }
                                for p in engine.players
                            ],
                        },
                        "expectedObs": [float(x) for x in obs],
                        "expectedMask": [bool(m) for m in mask],
                        "expectedLogits": [float(x) for x in logits],
                        "expectedProbs": [float(x) for x in probs],
                    }
                )
                collected_for_cfg += 1

            legal = np.flatnonzero(engine.get_action_mask(pid))
            engine.step_action(int(rng.choice(legal)))
            step_i += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"samples": samples}, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained MaskablePPO Actor MLP to JSON.")
    parser.add_argument("--model", type=str, required=True, help="Path to MaskablePPO .zip checkpoint")
    parser.add_argument("--output", type=str, default="web/public/weights.json", help="Destination weights.json path")
    parser.add_argument("--decimals", type=int, default=6, help="Decimal places to round exported floats")
    parser.add_argument(
        "--fixtures",
        type=str,
        default=None,
        help="Optional path to write Python<->TS parity test fixtures JSON",
    )
    args = parser.parse_args()

    model = MaskablePPO.load(args.model, device="cpu")
    out_path = export_model_to_json(model, args.output, decimals=args.decimals)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported actor weights to {out_path} ({size_kb:.1f} KB)")

    if args.fixtures:
        fix_path = generate_parity_fixtures(out_path, args.fixtures)
        print(f"Wrote parity fixtures to {fix_path}")


if __name__ == "__main__":
    main()
