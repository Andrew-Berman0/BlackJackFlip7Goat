"""Tests verifying exact Actor MLP weight export parity between PyTorch and JSON/NumPy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from export_weights import export_model_to_json, generate_parity_fixtures, load_weights_bot
from flip7.cards import NUM_ACTIONS, OBS_SIZE
from flip7.env import Flip7Env


def test_exported_weights_match_pytorch_logits(tmp_path: Path) -> None:
    env = ActionMasker(Flip7Env(seed=7), lambda e: e.action_masks())
    model = MaskablePPO(
        "MlpPolicy",
        env,
        gamma=0.995,
        n_steps=64,
        batch_size=32,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.Tanh),
        device="cpu",
        seed=123,
    )

    weights_path = tmp_path / "weights.json"
    export_model_to_json(model, weights_path, decimals=6)
    json_bot = load_weights_bot(weights_path, deterministic=True)

    # Compare logits across 20 real observations
    obs, _ = env.reset(seed=55)
    for _ in range(20):
        mask = env.action_masks()
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_t, action_masks=mask[None, :])
            # Raw unmasked logits come directly from action_net(latent_pi)
            latent_pi = model.policy.mlp_extractor.forward_actor(obs_t)
            torch_logits = model.policy.action_net(latent_pi).squeeze(0).numpy()
            torch_probs = dist.distribution.probs.squeeze(0).numpy()

        np_logits = json_bot.forward_logits(obs)
        assert np_logits.shape == (NUM_ACTIONS,)
        np.testing.assert_allclose(np_logits, torch_logits, atol=1e-4, rtol=1e-4)

        # Verify masked softmax probs also match PyTorch distribution
        masked = np.where(mask, np_logits, -np.inf)
        exps = np.where(mask, np.exp(masked - np.max(masked)), 0.0)
        np_probs = exps / np.sum(exps)
        np.testing.assert_allclose(np_probs, torch_probs, atol=1e-4, rtol=1e-4)

        legal = np.flatnonzero(mask)
        obs, _, done, _, _ = env.step(int(legal[0]))
        if done:
            obs, _ = env.reset()

    # Verify parity fixture generator writes valid samples
    fixtures_path = tmp_path / "fixtures.json"
    generate_parity_fixtures(weights_path, fixtures_path, num_samples=12)
    assert fixtures_path.exists()
    assert obs.shape == (OBS_SIZE,)
