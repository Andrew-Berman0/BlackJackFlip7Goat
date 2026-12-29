"""MaskablePPO training pipeline for Flip 7 with gated self-play and heuristic bots."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from export_weights import (
    export_model_to_json,
    extract_actor_layers_numpy,
    generate_parity_fixtures,
)
from flip7.bots import NumpyMLPPolicyBot, default_heuristic_bots
from flip7.engine import Flip7Engine, RoundPhase
from flip7.env import Flip7Env

# Uniform average of 1/N for N in {2, 3, 4, 5, 6, 7, 8}
EQUAL_SKILL_BASELINE_WR = float(np.mean([1.0 / n for n in range(2, 9)]))  # ~0.2454


def linear_schedule(initial_lr: float, final_lr: float) -> Callable[[float], float]:
    """SB3 learning-rate schedule: progress_remaining goes from 1.0 -> 0.0."""

    def _schedule(progress_remaining: float) -> float:
        return final_lr + (initial_lr - final_lr) * progress_remaining

    return _schedule


def make_masked_env(
    seed: int,
    shaping_coef: float,
    self_play_prob: float,
    handicap_prob: float,
) -> Callable[[], ActionMasker]:
    def _init() -> ActionMasker:
        env = Flip7Env(
            num_players_range=(2, 8),
            target_scores=(200, 300, 500),
            handicap_prob=handicap_prob,
            self_play_prob=self_play_prob,
            shaping_coef=shaping_coef,
            seed=seed,
        )
        return ActionMasker(env, lambda e: e.action_masks())

    return _init


def evaluate_policy_vs_heuristics(
    model: MaskablePPO,
    num_games: int = 210,
    seed: int = 9999,
) -> dict[str, float]:
    """Evaluate the deterministic policy against scripted bots across 2-8 players & 200/300/500 targets."""
    layers, activation = extract_actor_layers_numpy(model)
    agent_bot = NumpyMLPPolicyBot(layers=layers, activation=activation, deterministic=True, name="agent")
    heuristics = default_heuristic_bots()
    rng = np.random.default_rng(seed)

    wins = 0
    wins_by_players: dict[int, list[int]] = {n: [0, 0] for n in range(2, 9)}
    total_rounds = 0

    for g in range(num_games):
        num_players = 2 + (g % 7)  # Even coverage of 2, 3, 4, 5, 6, 7, 8 players
        target = (200, 300, 500)[g % 3]
        agent_pid = int(rng.integers(0, num_players))
        seat_bots = {
            pid: (agent_bot if pid == agent_pid else heuristics[(pid + g) % len(heuristics)])
            for pid in range(num_players)
        }
        engine = Flip7Engine(
            num_players=num_players,
            target_score=target,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        while engine.phase != RoundPhase.GAME_OVER:
            pid = engine.decision_pid
            assert pid is not None
            action = seat_bots[pid].select_action(engine, pid)
            engine.step_action(action)

        won = int(engine.winner == agent_pid)
        wins += won
        wins_by_players[num_players][0] += won
        wins_by_players[num_players][1] += 1
        total_rounds += engine.round_number

    metrics = {
        "overall_win_rate": wins / max(1, num_games),
        "avg_rounds": total_rounds / max(1, num_games),
    }
    for n, (w, total) in wins_by_players.items():
        metrics[f"win_rate_{n}p"] = w / max(1, total)
    return metrics


class SelfPlayAndEvalCallback(BaseCallback):
    """Win-rate gated self-play curriculum + heuristic evaluation + shaping annealing.

    Phase 1 (Warmup): 100% scripted heuristic opponents until eval WR >= `self_play_unlock_wr`
      (clearly above the 24.5% equal-skill baseline across 2-8 players).
    Phase 2 (Self-Play): Once unlocked, smoothly ramps `self_play_prob` toward `target_self_play_prob`
      as qualified snapshots enter the rolling pool, while gating snapshots so weak regressions
      never pollute the opponent pool.
    """

    def __init__(
        self,
        total_timesteps: int,
        eval_freq: int = 50_000,
        pool_size: int = 12,
        eval_games: int = 210,
        target_self_play_prob: float = 0.70,
        self_play_unlock_wr: float = 0.32,
        initial_shaping_coef: float = 0.0005,
        shaping_anneal_frac: float = 0.50,
        checkpoint_dir: Path = Path("models"),
        export_path: Path | None = Path("web/public/weights.json"),
        seed_from_initial: bool = False,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.total_timesteps = max(1, total_timesteps)
        self.eval_freq = eval_freq
        self.pool_size = pool_size
        self.eval_games = eval_games
        self.target_self_play_prob = target_self_play_prob
        self.self_play_unlock_wr = self_play_unlock_wr
        self.initial_shaping_coef = initial_shaping_coef
        self.shaping_anneal_frac = shaping_anneal_frac
        self.checkpoint_dir = checkpoint_dir
        self.export_path = export_path
        self.seed_from_initial = seed_from_initial

        self._snapshot_pool: deque[NumpyMLPPolicyBot] = deque(maxlen=pool_size)
        self._last_eval_step = 0
        self.best_win_rate = -1.0
        self.top_checkpoints: list[tuple[float, Path]] = []  # top-3 (wr, path)
        self.self_play_unlocked = False
        self.current_self_play_prob = 0.0
        self._start_time = time.time()

    def _sync_envs(self, shaping_coef: float) -> None:
        pool_list = list(self._snapshot_pool)
        for env in self.training_env.envs:  # type: ignore[attr-defined]
            unwrapped = env.unwrapped
            unwrapped.set_self_play_pool(pool_list)
            unwrapped.set_self_play_prob(self.current_self_play_prob)
            unwrapped.set_shaping_coef(shaping_coef)

    def _current_shaping(self) -> float:
        if self.initial_shaping_coef <= 0.0 or self.shaping_anneal_frac <= 0.0:
            return self.initial_shaping_coef
        frac = min(1.0, self.num_timesteps / (self.total_timesteps * self.shaping_anneal_frac))
        return self.initial_shaping_coef * (1.0 - frac)

    def _push_snapshot(self) -> None:
        layers, activation = extract_actor_layers_numpy(self.model)  # type: ignore[arg-type]
        snap = NumpyMLPPolicyBot(
            layers=layers,
            activation=activation,
            deterministic=False,
            name=f"snapshot_{self.num_timesteps}",
            seed=self.num_timesteps + 17,
        )
        self._snapshot_pool.append(snap)
        # Smooth ramp from 0.25 -> target_self_play_prob over the first 4 qualified snapshots
        ramp = min(1.0, len(self._snapshot_pool) / 4.0)
        self.current_self_play_prob = (0.25 + 0.75 * ramp) * self.target_self_play_prob

    def _run_eval(self) -> None:
        metrics = evaluate_policy_vs_heuristics(self.model, num_games=self.eval_games)  # type: ignore[arg-type]
        wr = metrics["overall_win_rate"]
        elapsed = time.time() - self._start_time
        shaping = self._current_shaping()

        # Check self-play unlock & quality-gated snapshot promotion
        promoted = False
        if not self.self_play_unlocked and wr >= self.self_play_unlock_wr:
            self.self_play_unlocked = True
            self._push_snapshot()
            promoted = True
        elif self.self_play_unlocked:
            # Promote snapshot only if it's near or above best quality (never pollute with weak dips)
            gate = max(self.self_play_unlock_wr, self.best_win_rate - 0.03)
            if wr >= gate:
                self._push_snapshot()
                promoted = True

        self._sync_envs(shaping)

        if self.verbose:
            phase_str = (
                f"SP {int(round(self.current_self_play_prob * 100)):2d}%"
                if self.self_play_unlocked
                else "WARMUP"
            )
            tag = " +snap" if promoted else ""
            print(
                f"[{self.num_timesteps:>9,d} | {elapsed:6.1f}s | {phase_str}] "
                f"Eval WR={wr*100:5.1f}% "
                f"(2p:{metrics['win_rate_2p']*100:4.0f}% "
                f"3p:{metrics['win_rate_3p']*100:4.0f}% "
                f"4p:{metrics['win_rate_4p']*100:4.0f}% "
                f"5p:{metrics['win_rate_5p']*100:4.0f}% "
                f"6p:{metrics['win_rate_6p']*100:4.0f}% "
                f"7p:{metrics['win_rate_7p']*100:4.0f}% "
                f"8p:{metrics['win_rate_8p']*100:4.0f}%) "
                f"| pool={len(self._snapshot_pool):2d}{tag} | shape={shaping:.5f}",
                flush=True,
            )

        for k, v in metrics.items():
            self.logger.record(f"eval/{k}", v)
        self.logger.record("train/self_play_prob", self.current_self_play_prob)
        self.logger.record("train/shaping_coef", shaping)

        # Save top-3 checkpoints so the final 2,100-game shootout picks the true champion
        if len(self.top_checkpoints) < 3 or wr > self.top_checkpoints[-1][0]:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = self.checkpoint_dir / f"ckpt_{self.num_timesteps}.zip"
            self.model.save(ckpt_path)
            self.top_checkpoints.append((wr, ckpt_path))
            self.top_checkpoints.sort(key=lambda pair: pair[0], reverse=True)
            while len(self.top_checkpoints) > 3:
                _, evicted = self.top_checkpoints.pop()
                if evicted.exists():
                    evicted.unlink()

        if wr > self.best_win_rate:
            self.best_win_rate = wr
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            best_zip = self.checkpoint_dir / "best_model.zip"
            self.model.save(best_zip)
            if self.export_path is not None:
                export_model_to_json(
                    self.model,  # type: ignore[arg-type]
                    self.export_path,
                    metadata={
                        "timesteps": int(self.num_timesteps),
                        "eval_win_rate": round(wr, 4),
                        "win_rate_2p": round(metrics["win_rate_2p"], 4),
                        "win_rate_4p": round(metrics["win_rate_4p"], 4),
                        "win_rate_6p": round(metrics["win_rate_6p"], 4),
                        "win_rate_8p": round(metrics["win_rate_8p"], 4),
                    },
                )

    def _on_training_start(self) -> None:
        """When resuming a strong checkpoint, baseline-eval it and seed self-play immediately."""
        if self.seed_from_initial:
            self._run_eval()

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_eval()
        return True


def train(args: argparse.Namespace) -> Path:
    vec_env = DummyVecEnv(
        [
            make_masked_env(
                seed=args.seed + i * 100,
                shaping_coef=args.shaping_coef,
                # Always start at 0% self-play until gated unlock triggers
                self_play_prob=0.0,
                handicap_prob=args.handicap_prob,
            )
            for i in range(args.n_envs)
        ]
    )

    pi_hidden = [int(x) for x in args.net_arch.split(",")]
    vf_hidden = [int(x) for x in args.critic_arch.split(",")]
    policy_kwargs = dict(
        net_arch=dict(pi=pi_hidden, vf=vf_hidden),
        activation_fn=torch.nn.Tanh,
    )
    lr_sched = linear_schedule(args.lr, args.lr_end)

    if args.resume:
        print(f"Resuming training from {args.resume}", flush=True)
        model = MaskablePPO.load(args.resume, env=vec_env, device=args.device)
        model.learning_rate = lr_sched
        model.lr_schedule = lr_sched
    else:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            gamma=0.995,
            learning_rate=lr_sched,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            ent_coef=args.ent_coef,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            device=args.device,
            verbose=0,
        )

    checkpoint_dir = Path(args.checkpoint_dir)
    export_path = Path(args.export_path) if args.export_path else None

    callback = SelfPlayAndEvalCallback(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        pool_size=args.pool_size,
        eval_games=args.eval_games,
        target_self_play_prob=args.self_play_prob,
        self_play_unlock_wr=args.self_play_unlock_wr,
        initial_shaping_coef=args.shaping_coef,
        shaping_anneal_frac=args.shaping_anneal_frac,
        checkpoint_dir=checkpoint_dir,
        export_path=export_path,
        seed_from_initial=bool(args.resume),
        verbose=1,
    )

    print(
        f"Training Flip 7 MaskablePPO | actor={pi_hidden} critic={vf_hidden} | gamma=0.995 | "
        f"timesteps={args.timesteps:,} | envs={args.n_envs} | "
        f"unlock_sp_wr={args.self_play_unlock_wr*100:.0f}% (baseline={EQUAL_SKILL_BASELINE_WR*100:.1f}%)",
        flush=True,
    )
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)

    # 2,100-game final championship shootout (300 games per player count 2..8) across final + top-3 checkpoints
    final_eval_games = max(args.shootout_games, args.eval_games)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_zip = checkpoint_dir / "final_model.zip"
    model.save(final_zip)

    candidates: list[tuple[str, MaskablePPO]] = [("final_model", model)]
    seen_paths: set[Path] = set()
    for _, ckpt_path in callback.top_checkpoints:
        if ckpt_path.exists() and ckpt_path not in seen_paths:
            seen_paths.add(ckpt_path)
            candidates.append((ckpt_path.stem, MaskablePPO.load(ckpt_path, device="cpu")))

    print(
        f"\n--- Final {final_eval_games}-Game Championship Shootout ({len(candidates)} candidates) ---",
        flush=True,
    )
    chosen_name = ""
    chosen_model = model
    chosen_metrics: dict[str, float] = {"overall_win_rate": -1.0}
    for name, cand_model in candidates:
        m = evaluate_policy_vs_heuristics(cand_model, num_games=final_eval_games, seed=20260)
        print(
            f"  {name:<16s} WR={m['overall_win_rate']*100:5.1f}% "
            f"(2p:{m['win_rate_2p']*100:4.0f}% "
            f"3p:{m['win_rate_3p']*100:4.0f}% "
            f"4p:{m['win_rate_4p']*100:4.0f}% "
            f"5p:{m['win_rate_5p']*100:4.0f}% "
            f"6p:{m['win_rate_6p']*100:4.0f}% "
            f"7p:{m['win_rate_7p']*100:4.0f}% "
            f"8p:{m['win_rate_8p']*100:4.0f}%)",
            flush=True,
        )
        if m["overall_win_rate"] > chosen_metrics["overall_win_rate"]:
            chosen_name = name
            chosen_model = cand_model
            chosen_metrics = m

    print(
        f"Champion: {chosen_name} ({chosen_metrics['overall_win_rate']*100:.1f}% WR on {final_eval_games} games)",
        flush=True,
    )
    chosen_model.save(checkpoint_dir / "best_model.zip")

    if export_path is not None:
        out = export_model_to_json(
            chosen_model,
            export_path,
            metadata={
                "timesteps": int(args.timesteps),
                "eval_win_rate": round(chosen_metrics["overall_win_rate"], 4),
                "win_rate_2p": round(chosen_metrics["win_rate_2p"], 4),
                "win_rate_4p": round(chosen_metrics["win_rate_4p"], 4),
                "win_rate_6p": round(chosen_metrics["win_rate_6p"], 4),
                "win_rate_8p": round(chosen_metrics["win_rate_8p"], 4),
                "net_arch": pi_hidden,
                "critic_arch": vf_hidden,
            },
        )
        print(f"Exported best Actor MLP weights -> {out} ({out.stat().st_size / 1024.0:.1f} KB)", flush=True)
        if args.fixtures_path:
            fix = generate_parity_fixtures(out, args.fixtures_path)
            print(f"Generated Python<->TS parity fixtures -> {fix}", flush=True)

    vec_env.close()
    return final_zip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Flip 7 MaskablePPO agent via gated self-play.")
    p.add_argument("--timesteps", type=int, default=2_500_000, help="Total training timesteps")
    p.add_argument("--n-envs", type=int, default=16, help="Parallel environments")
    p.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per env")
    p.add_argument("--batch-size", type=int, default=1024, help="Minibatch size")
    p.add_argument("--n-epochs", type=int, default=6, help="PPO epochs per update")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    p.add_argument("--lr-end", type=float, default=3e-5, help="Final learning rate after linear decay")
    p.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient")
    p.add_argument("--net-arch", type=str, default="256,128", help="Comma-separated Actor hidden layer sizes")
    p.add_argument("--critic-arch", type=str, default="512,256", help="Comma-separated Critic hidden layer sizes (discarded on export)")
    p.add_argument("--shaping-coef", type=float, default=0.0004, help="Initial banked-points shaping reward")
    p.add_argument(
        "--shaping-anneal-frac",
        type=float,
        default=0.45,
        help="Fraction of training over which shaping reward anneals to 0.0",
    )
    p.add_argument("--self-play-prob", type=float, default=0.70, help="Target self-play opponent fraction once unlocked")
    p.add_argument(
        "--self-play-unlock-wr",
        type=float,
        default=0.32,
        help="Eval WR vs heuristics required to unlock self-play (baseline across 2-8p is 24.5%)",
    )
    p.add_argument("--handicap-prob", type=float, default=0.30, help="Fraction of games with starting handicaps")
    p.add_argument("--eval-freq", type=int, default=250_000, help="Steps between evaluations & gated snapshot checks")
    p.add_argument("--eval-games", type=int, default=350, help="Number of games per periodic evaluation")
    p.add_argument("--shootout-games", type=int, default=2100, help="Games in final top-3 checkpoint championship shootout")
    p.add_argument("--pool-size", type=int, default=12, help="Max self-play snapshots kept in pool")
    p.add_argument("--checkpoint-dir", type=str, default="models", help="Directory for .zip checkpoints")
    p.add_argument("--export-path", type=str, default="web/public/weights.json", help="Exported weights.json path")
    p.add_argument(
        "--fixtures-path",
        type=str,
        default="web/src/inference/parity_fixtures.json",
        help="Optional parity fixture JSON path",
    )
    p.add_argument("--resume", type=str, default=None, help="Optional checkpoint .zip to resume from")
    p.add_argument("--device", type=str, default="cpu", help="PyTorch device (cpu is fastest for small MLPs)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
