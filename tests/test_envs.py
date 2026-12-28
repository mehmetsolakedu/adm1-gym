"""Unit tests for all 4 ADM1-Gym Gymnasium environments, splits, ramp limits, and safety wrapper."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

import adm1_gym  # noqa: F401
from adm1_gym import EVAL_ID_SEEDS, EVAL_OOD_SEEDS, SCENARIO_REGISTRY, SafetyShieldWrapper


@pytest.mark.parametrize("env_id", list(SCENARIO_REGISTRY.keys()))
def test_gymnasium_check_env(env_id: str) -> None:
    env = gym.make(env_id)
    check_env(env.unwrapped, skip_render_check=True)
    shielded = SafetyShieldWrapper(gym.make(env_id).unwrapped)
    check_env(shielded, skip_render_check=True)


@pytest.mark.parametrize("env_id", list(SCENARIO_REGISTRY.keys()))
def test_deterministic_reproducibility_and_split_separation(env_id: str) -> None:
    e1 = gym.make(env_id, split="eval_id").unwrapped
    e2 = gym.make(env_id, split="eval_id").unwrapped
    e_ood = gym.make(env_id, split="eval_ood").unwrapped

    o1, _ = e1.reset(seed=EVAL_ID_SEEDS[0])
    o2, _ = e2.reset(seed=EVAL_ID_SEEDS[0])
    o_ood, _ = e_ood.reset(seed=EVAL_OOD_SEEDS[0])
    np.testing.assert_allclose(o1, o2, atol=1e-7)

    a = np.array([0.2, -0.3], dtype=np.float32)
    n1, r1, t1, tr1, i1 = e1.step(a)
    n2, r2, t2, tr2, i2 = e2.step(a)
    np.testing.assert_allclose(n1, n2, atol=1e-7)
    assert r1 == pytest.approx(r2)
    assert i1["solver_failed"] is False
    # Verify ID and OOD disturbances differ over the episode
    assert not np.allclose(e1._disturbances.influent_seq, e_ood._disturbances.influent_seq) or not np.allclose(
        e1._disturbances.price_seq, e_ood._disturbances.price_seq
    ) or not np.allclose(e1._disturbances.stream_a_seq, e_ood._disturbances.stream_a_seq)


@pytest.mark.parametrize("env_id", list(SCENARIO_REGISTRY.keys()))
def test_ramp_rate_limits_enforced(env_id: str) -> None:
    env = gym.make(env_id, split="eval_id").unwrapped
    env.reset(seed=EVAL_ID_SEEDS[0])
    u0 = env._u_prev.copy()
    # Jump straight to upper bound +1.0
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    delta = np.abs(info["u_exec"] - u0)
    assert np.all(delta <= env.u_max_ramp + 1e-6)


def test_delayed_vfa_causality() -> None:
    env = gym.make("ADM1-DelayedVFA-v0", split="eval_id").unwrapped
    obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
    initial_lab = float(obs[6])
    for _ in range(3):
        obs, _, _, _, info = env.step(np.array([0.9, -1.0], dtype=np.float32))
        assert float(obs[6]) == pytest.approx(initial_lab, abs=1e-6)
        assert info["lab_vfa_age_days"] > 0.0


def test_train_reset_preserves_charge_balance_and_gas_pressure() -> None:
    env = gym.make("ADM1-OLRShock-v0", split="train", enable_noise=False).unwrapped
    for s in range(15):
        obs, info = env.reset(seed=s)
        assert 7.45 < info["pH"] < 7.48, f"Charge balance broken at seed {s}: pH={info['pH']}"
        assert 2400.0 < float(obs[0]) < 2600.0, f"Gas pressure spike at seed {s}: q_gas={obs[0]}"


def test_fail_fast_invalid_split_and_backend() -> None:
    from adm1_gym.model import ADM1Solver

    with pytest.raises(ValueError):
        ADM1Solver(backend="numba_rodas4p")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gym.make("ADM1-OLRShock-v0", split="nonexistent")


def test_flexbiogas_terminal_soc_settlement() -> None:
    env = gym.make("ADM1-FlexBiogas-v0", split="eval_id", episode_days=1.0).unwrapped  # 4 steps
    env.reset(seed=EVAL_ID_SEEDS[0])
    last_info = {}
    for _ in range(4):
        _, _, _, trunc, last_info = env.step(np.array([0.0, -1.0], dtype=np.float32))
    assert trunc is True
    assert "terminal_soc_eur" in last_info
    assert last_info["terminal_soc_eur"] != 0.0


def test_env_atol_mode_and_nonfinite_action_guards() -> None:
    # gym.make must forward atol_mode="component" directly to ADM1Solver
    env = gym.make("ADM1-OLRShock-v0", split="eval_id", atol_mode="component").unwrapped
    assert env.solver.atol_mode == "component"
    env.reset(seed=EVAL_ID_SEEDS[0])

    # Unshielded env explicitly terminates on NaN action without propagating NaN into u_exec
    obs, rew, term, trunc, info = env.step(np.array([np.nan, 0.0], dtype=np.float32))
    assert term is True and trunc is False
    assert info["solver_failed"] is True and info["solver_error_code"] == -13
    assert np.all(np.isfinite(info["u_exec"])) and np.all(np.isfinite(obs))

    # SafetyShieldWrapper intercepts NaN policy actions and projects to a finite safe action
    shielded = SafetyShieldWrapper(gym.make("ADM1-OLRShock-v0", split="eval_id").unwrapped)
    shielded.reset(seed=EVAL_ID_SEEDS[0])
    obs_s, rew_s, term_s, _, info_s = shielded.step(np.array([np.nan, 0.0], dtype=np.float32))
    assert term_s is False and info_s["solver_failed"] is False
    assert info_s["shield_intervened"] is True
    assert np.all(np.isfinite(info_s["u_exec"])) and np.all(np.isfinite(obs_s))


