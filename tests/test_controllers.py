"""Smoke tests for all controller families (PI, MPC, NMPC-Oracle, PPO-Lag, SB3 RL, Shielded)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import adm1_gym  # noqa: F401
from adm1_gym import EVAL_ID_SEEDS, SCENARIO_REGISTRY, SafetyShieldWrapper
from adm1_gym.controllers import (
    PPOLagConfig,
    PPOLagrangianController,
    build_classical_controller,
    evaluate_controller,
)


@pytest.mark.parametrize("env_id", list(SCENARIO_REGISTRY.keys()))
def test_pi_and_realistic_mpc_rollout(env_id: str) -> None:
    for ctrl_name in ("PI", "MPC"):
        ctrl = build_classical_controller(env_id, ctrl_name)
        env = gym.make(env_id, split="eval_id").unwrapped
        obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
        ctrl.reset()
        for _ in range(12):
            act = ctrl.act(obs, env.public_spec())
            assert act.shape == (2,)
            assert np.all(np.isfinite(act))
            obs, rew, term, trunc, info = env.step(act)
            assert np.isfinite(rew)
            assert info["solver_failed"] is False
            if term or trunc:
                break


def test_nmpc_oracle_and_ppo_lag_smoke() -> None:
    env_id = "ADM1-OLRShock-v0"
    oracle = build_classical_controller(env_id, "NMPC-Oracle")
    env = gym.make(env_id, split="eval_id").unwrapped
    obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
    oracle.reset()
    for _ in range(5):
        act = oracle.act_privileged(obs, env)
        obs, rew, term, trunc, info = env.step(act)
        assert np.isfinite(rew) and not info["solver_failed"]

    # Quick 1-update PPO-Lag training smoke test
    train_env = gym.make(env_id, split="train").unwrapped
    cfg = PPOLagConfig(total_timesteps=480, rollout_steps=480, epochs=2, minibatch_size=64)
    ppo_lag = PPOLagrangianController(obs_dim=int(train_env.observation_space.shape[0]), cfg=cfg, seed=0)
    stats = ppo_lag.train(train_env)
    assert stats["train_env_steps"] == 480
    rows, _ = evaluate_controller(env_id, ppo_lag, "eval_id", (EVAL_ID_SEEDS[0],))
    assert len(rows) == 1
    assert rows[0]["solver_failure_rate_pct"] == 0.0
    assert rows[0]["shield_intervention_pct"] == 0.0


def test_safety_shield_telemetry_separates_raw_and_executed() -> None:
    raw_env = gym.make("ADM1-OLRShock-v0", split="eval_id").unwrapped
    env = SafetyShieldWrapper(raw_env)
    obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
    raw_cmd = np.array([1.0, -1.0], dtype=np.float32)
    intervened_any = False
    for _ in range(100):
        obs, rew, term, trunc, info = env.step(raw_cmd)
        assert "raw_policy_action" in info and "shielded_action" in info
        np.testing.assert_allclose(info["raw_action"], raw_cmd, atol=1e-6)
        if info["shield_intervened"]:
            intervened_any = True
        if term or trunc:
            break
    assert intervened_any


def test_sb3_ppo_and_sac_train_smoke() -> None:
    from adm1_gym.controllers import train_rl_controller

    for algo in ("PPO", "SAC"):
        ctrl, stats, hist = train_rl_controller("ADM1-OLRShock-v0", algo, seed=0, total_timesteps=2400)
        assert stats["train_env_steps"] >= 2400
        assert len(hist) >= 1
        rows, _ = evaluate_controller("ADM1-OLRShock-v0", ctrl, "eval_id", (EVAL_ID_SEEDS[0],))
        assert rows[0]["solver_failure_rate_pct"] == 0.0


def test_codigestion_mpc_ph_anchoring_reduces_ood_acidification() -> None:
    from adm1_gym import EVAL_OOD_V15_FINAL_SEEDS
    from adm1_gym.controllers import RealisticMPCController

    env_id = "ADM1-CoDigestionAmmonia-v0"
    seed = (EVAL_OOD_V15_FINAL_SEEDS[1],)
    mpc_fixed = RealisticMPCController("CoDigestionAmmonia-v0", anchor_ph=True)
    mpc_legacy = RealisticMPCController("CoDigestionAmmonia-v0", anchor_ph=False)

    rows_fixed, _ = evaluate_controller(env_id, mpc_fixed, "eval_ood_v15_final", seed)
    rows_legacy, _ = evaluate_controller(env_id, mpc_legacy, "eval_ood_v15_final", seed)
    assert rows_fixed[0]["violation_rate_pct"] == 0.0
    assert rows_fixed[0]["min_pH"] >= 6.7
    assert rows_fixed[0]["violation_rate_pct"] < rows_legacy[0]["violation_rate_pct"]

