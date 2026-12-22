"""Comprehensive E4 parity, isolation, checkpointing, LP, integer-threshold, and P09 tests for v1.5."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from decimal import Decimal
from pathlib import Path
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pandas as pd
import pytest

import adm1_gym  # noqa: F401
from adm1_gym import (
    EVAL_ID_SEEDS,
    EVAL_OOD_SEEDS,
    EVAL_OOD_V15_FINAL_SEEDS,
    FrameStackWrapper,
    PlantPublicSpec,
    SCENARIO_REGISTRY,
    SPLIT_SPECS,
    SafetyShieldWrapper,
    StrictObsOnlyWrapper,
)
from adm1_gym.controllers import (
    NMPCOracleController,
    PIController,
    PPOLagConfig,
    PPOLagrangianController,
    RealisticMPCController,
    evaluate_controller,
    evaluate_privileged_controller,
    load_sb3_eval_controller,
    train_rl_controller,
)
from adm1_gym.envs.disturbances import SPLIT_IDS, generate_disturbances
from adm1_gym.envs.wrappers import (
    PRIVILEGED_INFO_KEYS,
    PUBLIC_CONTROLLER_INFO_ALLOWLIST,
    TRAINING_TELEMETRY_ALLOWLIST,
)
from adm1_gym.evaluation.conservation_addendum import run_two_endpoint_mass_balance_refinement
from adm1_gym.evaluation.lp_ceiling import solve_flexbiogas_fixed_feed_lp
from adm1_gym.evaluation.metrics import (
    aggregate_benchmark_table,
    decimal_mean,
    decimal_round_half_up,
    es05_lower,
    es95_upper,
    exact_violation_pct_decimal,
    holm_bonferroni,
    is_safe_exact_int,
    two_way_crossed_bootstrap,
)


def test_split_specs_collision_free_and_scenario_specific_ood() -> None:
    # 1. split_id collision-free across all splits
    ids = [spec.split_id for spec in SPLIT_SPECS.values()]
    assert len(ids) == len(set(ids))
    assert SPLIT_SPECS["eval_ood"].split_id == 3
    assert SPLIT_SPECS["eval_ood_v15_final"].split_id == 4
    assert SPLIT_SPECS["eval_ood_v15_final"].is_ood is True
    assert SPLIT_IDS["eval_ood_v15_final"] == 4
    assert len(EVAL_OOD_V15_FINAL_SEEDS) == 30
    assert EVAL_OOD_V15_FINAL_SEEDS[0] == 21100 and EVAL_OOD_V15_FINAL_SEEDS[-1] == 21129

    # 2. DelayedVFA: OOD noise_scale == 1.5, non-empty sample mask, delays strictly in [8, 10]
    d_del_ood = generate_disturbances("DelayedVFA-v0", 240, 0.25, "eval_ood_v15_final", 21100)
    d_del_id = generate_disturbances("DelayedVFA-v0", 240, 0.25, "eval_id", 10000)
    assert d_del_ood.noise_scale == 1.5
    assert bool(d_del_ood.vfa_sample_mask.any())
    delays_ood = d_del_ood.vfa_delay_steps[d_del_ood.vfa_sample_mask]
    assert np.all((delays_ood >= 8) & (delays_ood <= 10))
    # Negative check on eval_id
    assert d_del_id.noise_scale == 1.0
    delays_id = d_del_id.vfa_delay_steps[d_del_id.vfa_sample_mask]
    assert np.all((delays_id >= 4) & (delays_id <= 8))

    # 3. OLRShock: noise_scale == 1.0, OOD severe sugar/acid peaks exceed ID bounds
    d_olr_ood = generate_disturbances("OLRShock-v0", 240, 0.25, "eval_ood_v15_final", 21100)
    assert d_olr_ood.noise_scale == 1.0
    # Peak S_su spike under OOD amp in [1.45, 1.78] gives >= 18 * 1.45 = 26.1 above baseline
    assert float(np.max(d_olr_ood.influent_seq[:240, 0])) > 26.0
    assert float(np.min(d_olr_ood.influent_seq[:240, 24])) <= 0.015

    # 4. FlexBiogas: noise_scale == 1.0, OOD price volatility & 28<t<42d feed dip
    d_flex_ood = generate_disturbances("FlexBiogas-v0", 240, 0.25, "eval_ood_v15_final", 21100)
    d_flex_id = generate_disturbances("FlexBiogas-v0", 240, 0.25, "eval_id", 10000)
    assert d_flex_ood.noise_scale == 1.0
    # OOD price spread significantly wider than ID [0.01, 0.30] (midday negative/low trough or >0.30 spike)
    assert float(np.max(d_flex_ood.price_seq[:240]) - np.min(d_flex_ood.price_seq[:240])) > 0.28
    # Feed mean during 28 < t < 42 d (steps 113..167) is depressed vs outside
    assert float(np.mean(d_flex_ood.influent_seq[113:168, 13])) < float(np.mean(d_flex_ood.influent_seq[:100, 13]))
    assert d_flex_id.noise_scale == 1.0

    # 5. CoDigestionAmmonia: noise_scale == 1.0, OOD nitrogen surge (1.65x) + acidic carb slug (1.55x)
    cod_ood_max_sin = []
    cod_ood_max_ssu = []
    cod_id_max_sin = []
    cod_id_max_ssu = []
    for s_ood, s_id in zip(EVAL_OOD_V15_FINAL_SEEDS[:10], EVAL_ID_SEEDS):
        d_co = generate_disturbances("CoDigestionAmmonia-v0", 240, 0.25, "eval_ood_v15_final", s_ood)
        d_ci = generate_disturbances("CoDigestionAmmonia-v0", 240, 0.25, "eval_id", s_id)
        assert d_co.noise_scale == 1.0
        assert d_ci.noise_scale == 1.0
        cod_ood_max_sin.append(float(np.max(d_co.stream_a_seq[:240, 10])))
        cod_ood_max_ssu.append(float(np.max(d_co.stream_b_seq[:240, 0])))
        cod_id_max_sin.append(float(np.max(d_ci.stream_a_seq[:240, 10])))
        cod_id_max_ssu.append(float(np.max(d_ci.stream_b_seq[:240, 0])))
    assert float(np.mean(cod_ood_max_sin)) > 0.21 and float(np.mean(cod_id_max_sin)) < 0.19
    assert float(np.mean(cod_ood_max_ssu)) > 24.0 and float(np.mean(cod_id_max_ssu)) < 22.5


def test_public_spec_immutability_and_strict_obs_only_allowlist() -> None:
    raw = gym.make("ADM1-OLRShock-v0", split="eval_id").unwrapped
    spec = raw.public_spec()
    assert isinstance(spec.u_low, tuple)
    assert isinstance(spec.u_high, tuple)
    assert isinstance(spec.u_init, tuple)
    assert isinstance(spec.u_max_ramp, tuple)

    with pytest.raises(FrozenInstanceError):
        spec.v_liq = 9999.0  # type: ignore[misc]

    # Mutating returned arrays must NEVER affect the spec
    arr = spec.u_low_array()
    arr[:] = -999.0
    assert spec.u_low[0] == 60.0

    # Reject privileged keys in StrictObsOnlyWrapper allowlist
    for bad_key in PRIVILEGED_INFO_KEYS:
        with pytest.raises(ValueError):
            StrictObsOnlyWrapper(raw, allowlist=PUBLIC_CONTROLLER_INFO_ALLOWLIST | {bad_key})

    # Default allowlist keeps "step" (NOT "step_idx") and strips all 6 privileged keys
    strict = StrictObsOnlyWrapper(raw)
    obs, info0 = strict.reset(seed=EVAL_ID_SEEDS[0])
    assert set(info0.keys()).issubset(PUBLIC_CONTROLLER_INFO_ALLOWLIST)
    assert "step" in info0 and "step_idx" not in info0
    assert set(info0.keys()).isdisjoint(PRIVILEGED_INFO_KEYS)
    _, _, _, _, info1 = strict.step(np.array([0.0, 0.0], dtype=np.float32))
    assert set(info1.keys()).issubset(PUBLIC_CONTROLLER_INFO_ALLOWLIST)
    assert set(info1.keys()).isdisjoint(PRIVILEGED_INFO_KEYS)
    assert info1["step"] == 1

    # Training telemetry allowlist strips all 6 privileged keys while preserving cost & net_profit_eur
    train_wrap = StrictObsOnlyWrapper(raw, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
    train_wrap.reset(seed=EVAL_ID_SEEDS[0])
    _, _, _, _, info_t = train_wrap.step(np.array([0.0, 0.0], dtype=np.float32))
    assert set(info_t.keys()).isdisjoint(PRIVILEGED_INFO_KEYS)
    assert "cost" in info_t and "net_profit_eur" in info_t and "raw_reward" in info_t
    assert info_t["net_profit_eur"] != 0.0


def test_realistic_controllers_reject_env_and_oracle_isolated() -> None:
    raw = gym.make("ADM1-OLRShock-v0", split="eval_id").unwrapped
    obs, _ = raw.reset(seed=EVAL_ID_SEEDS[0])

    pi = PIController("OLRShock-v0")
    mpc = RealisticMPCController("OLRShock-v0")
    lag = PPOLagrangianController(obs_dim=len(obs), seed=0)
    oracle = NMPCOracleController("OLRShock-v0")

    for ctrl in (pi, mpc, lag):
        with pytest.raises(TypeError):
            ctrl.act(obs, raw)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        oracle.act(obs, raw.public_spec())
    with pytest.raises(TypeError):
        evaluate_controller("ADM1-OLRShock-v0", oracle, "eval_id", (EVAL_ID_SEEDS[0],))
    with pytest.raises(TypeError):
        evaluate_privileged_controller("ADM1-OLRShock-v0", pi, "eval_id", (EVAL_ID_SEEDS[0],))


def test_p02_codigestion_mpc_yield_adaptation_active() -> None:
    env = gym.make("ADM1-CoDigestionAmmonia-v0", split="eval_id").unwrapped
    obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
    spec = env.public_spec()
    a_seq = np.zeros((3, 2), dtype=np.float64)

    mpc_fix = RealisticMPCController("CoDigestionAmmonia-v0", use_yield_adaptation=True)
    mpc_fix._ch4_yield_hat = 10.0
    c_lo = mpc_fix._rollout_cost(a_seq, obs, spec)
    mpc_fix._ch4_yield_hat = 25.0
    c_hi = mpc_fix._rollout_cost(a_seq, obs, spec)
    assert c_hi < c_lo  # higher methane yield -> higher revenue -> strictly lower cost

    mpc_v1 = RealisticMPCController("CoDigestionAmmonia-v0", use_yield_adaptation=False)
    mpc_v1._ch4_yield_hat = 10.0
    c_v1_lo = mpc_v1._rollout_cost(a_seq, obs, spec)
    mpc_v1._ch4_yield_hat = 25.0
    c_v1_hi = mpc_v1._rollout_cost(a_seq, obs, spec)
    assert c_v1_lo == pytest.approx(c_v1_hi, abs=1e-12)


@pytest.mark.parametrize("horizon", [4, 12])
@pytest.mark.parametrize("optimizer", ["block_coord", "lbfgsb"])
def test_p03_oracle_terminal_horizon_no_double_counting(horizon: int, optimizer: str) -> None:
    assert "upper bound" not in (NMPCOracleController.__doc__ or "").lower()
    env = gym.make("ADM1-FlexBiogas-v0", split="eval_id", episode_days=4.0).unwrapped  # N=16 steps
    obs, _ = env.reset(seed=EVAL_ID_SEEDS[0])
    oracle = NMPCOracleController(
        "FlexBiogas-v0", horizon=horizon, optimizer=optimizer, fix_terminal_horizon=True  # type: ignore[arg-type]
    )
    assert oracle.max_solver_steps == 2000

    # Walk through all steps including step0 >= N - H up to step0 = N - 1
    for step0 in range(env.n_steps):
        expected_h = min(horizon, env.n_steps - step0)
        assert oracle._effective_horizon(env) == expected_h
        act = oracle.act_privileged(obs, env)
        assert act.shape == (2,) and np.all(np.isfinite(act))
        obs, _, term, trunc, info = env.step(act)
        assert not info["solver_failed"]
        if term or trunc:
            break

    # Explicitly verify step0 = N - 1 (last step) does NOT double-count terminal_soc_eur
    env2 = gym.make("ADM1-FlexBiogas-v0", split="eval_id", episode_days=4.0).unwrapped
    env2.reset(seed=EVAL_ID_SEEDS[0])
    env2._step_idx = env2.n_steps - 1
    u_one = np.array([[220.0, 2400.0]], dtype=np.float64)
    c_fixed = oracle._simulate_horizon(u_one, env2)
    oracle_legacy = NMPCOracleController("FlexBiogas-v0", horizon=1, fix_terminal_horizon=False)
    c_legacy = oracle_legacy._simulate_horizon(u_one, env2)
    # Legacy adds extra positive continuation term -> more negative cost (strictly smaller)
    assert c_legacy < c_fixed - 1.0


def test_frame_stack_wrapper_and_recurrent_ppo_reset_and_checkpoints(tmp_path: Path) -> None:
    # 1. FrameStackWrapper outside SafetyShieldWrapper passes check_env
    raw = gym.make("ADM1-DelayedVFA-v0", split="train").unwrapped
    wrapped = FrameStackWrapper(StrictObsOnlyWrapper(SafetyShieldWrapper(raw), allowlist=TRAINING_TELEMETRY_ALLOWLIST), k=11)
    check_env(wrapped, skip_render_check=True)
    obs0, _ = wrapped.reset(seed=0)
    assert obs0.shape == (110,)

    # 2. RecurrentPPO trains 1 full rollout (960 steps) and resets LSTM state cleanly
    rec_ctrl, rec_stats, _ = train_rl_controller(
        "ADM1-DelayedVFA-v0",
        "RecurrentPPO",
        seed=0,
        total_timesteps=1920,
        checkpoint_steps=(960,),
        checkpoint_dir=tmp_path,
    )
    assert rec_stats["train_env_steps"] == 1920
    assert 960 in rec_stats["checkpoints"]

    e_eval = gym.make("ADM1-DelayedVFA-v0", split="eval_id", episode_days=2.0).unwrapped
    spec = e_eval.public_spec()
    # Two identical episodes must produce bit-identical actions after reset()
    acts_1, acts_2 = [], []
    for buf in (acts_1, acts_2):
        o, _ = e_eval.reset(seed=EVAL_ID_SEEDS[0])
        rec_ctrl.reset()
        for _ in range(6):
            a = rec_ctrl.act(o, spec)
            buf.append(a)
            o, _, _, _, _ = e_eval.step(a)
    for a1, a2 in zip(acts_1, acts_2):
        np.testing.assert_array_equal(a1, a2)

    # Restore 960-step RecurrentPPO checkpoint cleanly
    ckpt_rec = load_sb3_eval_controller(
        "RecurrentPPO",
        "ADM1-DelayedVFA-v0",
        rec_stats["checkpoints"][960]["model_path"],
        rec_stats["checkpoints"][960]["vecnorm_path"],
    )
    o, _ = e_eval.reset(seed=EVAL_ID_SEEDS[0])
    ckpt_rec.reset()
    a_ckpt = ckpt_rec.act(o, spec)
    assert a_ckpt.shape == (2,) and np.all(np.isfinite(a_ckpt))

    # 3. PPO-Lag fix_trunc_cost=True decoupling + resume checkpoint exact parity
    env_full = StrictObsOnlyWrapper(
        gym.make("ADM1-DelayedVFA-v0", split="train", reward_safety_weight=0.0).unwrapped,
        allowlist=TRAINING_TELEMETRY_ALLOWLIST,
    )
    cfg_2 = PPOLagConfig(total_timesteps=1920, rollout_steps=960, epochs=2, minibatch_size=120, fix_trunc_cost=True)
    lag_full = PPOLagrangianController(obs_dim=10, cfg=cfg_2, seed=0)
    st_full = lag_full.train(env_full, checkpoint_steps=(960,), checkpoint_dir=tmp_path, checkpoint_prefix="lag_test")
    assert st_full["raw_binary_viols"] == st_full["pid_counted_viols"]

    # Load eval checkpoint at 960 and resume checkpoint to 1920 -> must match uninterrupted 1920
    eval_960 = PPOLagrangianController.load_eval_checkpoint(st_full["checkpoints"][960]["eval_path"])
    assert eval_960.act(o, spec).shape == (2,)

    env_res = StrictObsOnlyWrapper(
        gym.make("ADM1-DelayedVFA-v0", split="train", reward_safety_weight=0.0).unwrapped,
        allowlist=TRAINING_TELEMETRY_ALLOWLIST,
    )
    lag_res, _ = PPOLagrangianController.load_resume_checkpoint(st_full["checkpoints"][960]["resume_path"])
    lag_res.train(env_res, resume_from=st_full["checkpoints"][960]["resume_path"])
    np.testing.assert_allclose(lag_res.act(o, spec), lag_full.act(o, spec), atol=1e-6)
    assert lag_res.lam == pytest.approx(lag_full.lam, abs=1e-7)

    # 4. SAC preflight covering learning_starts=1200 + post-update checkpoint restore
    sac_ctrl, sac_stats, _ = train_rl_controller(
        "ADM1-OLRShock-v0",
        "SAC",
        seed=0,
        total_timesteps=1440,
        checkpoint_steps=(1260,),
        checkpoint_dir=tmp_path,
    )
    assert sac_stats["train_env_steps"] == 1440
    assert 1260 in sac_stats["checkpoints"]
    sac_restored = load_sb3_eval_controller(
        "SAC",
        "ADM1-OLRShock-v0",
        sac_stats["checkpoints"][1260]["model_path"],
        sac_stats["checkpoints"][1260]["vecnorm_path"],
    )
    e_olr = gym.make("ADM1-OLRShock-v0", split="eval_id").unwrapped
    o_olr, _ = e_olr.reset(seed=EVAL_ID_SEEDS[0])
    assert sac_restored.act(o_olr, e_olr.public_spec()).shape == (2,)


def test_exact_integer_safety_decimal_rounding_es95_and_crossed_bootstrap() -> None:
    # Real Round-5 §5.5 counterexample: FlexBiogas OOD SAC-Shield seed 3 -> 48 / 2400 = exact 2.0%
    counts = [5, 10, 10, 4, 3, 0, 1, 5, 6, 4]
    assert sum(counts) == 48
    assert is_safe_exact_int(sum(counts), 2400) is True
    assert exact_violation_pct_decimal(sum(counts), 2400) == Decimal("2")
    assert is_safe_exact_int(49, 2400) is False

    # Round-5 exact rounding cases + permutation invariance
    assert decimal_round_half_up(Decimal("7.825"), 2) == Decimal("7.83")
    assert decimal_round_half_up(Decimal("4.45"), 1) == Decimal("4.5")
    assert decimal_round_half_up(Decimal("23.175"), 2) == Decimal("23.18")
    assert decimal_round_half_up(Decimal("7.725"), 2) == Decimal("7.73")

    vals = [1.234567, 9.876543, 0.000123, 7.825, 4.45, 2.0]
    m0 = decimal_mean(vals)
    rng = np.random.default_rng(123)
    for _ in range(10):
        perm = rng.permutation(vals).tolist()
        assert decimal_mean(perm) == m0

    # Exact ES95 & ES05 fractional boundary weight for n=30 (m = 1.5)
    sample30 = list(range(1, 31))
    assert es95_upper(sample30) == pytest.approx((1.0 * 30.0 + 0.5 * 29.0) / 1.5, rel=1e-12)
    assert es05_lower(sample30) == pytest.approx((1.0 * 1.0 + 0.5 * 2.0) / 1.5, rel=1e-12)

    # Deterministic controller seed_std must be NaN (JSON null), not 0.0
    ep_df = pd.DataFrame(
        [
            {
                "scenario": "OLRShock-v0",
                "split": "eval_id",
                "controller": "PI",
                "seed": 0,
                "episode_seed": 10000 + i,
                "steps": 240.0,
                "planned_steps": 240,
                "eff_viol_steps": counts[i],
                "solver_fails": 0.0,
                "completed": 1.0,
                "crashed": 0.0,
                "crashed_souring": 0.0,
                "crashed_solver": 0.0,
                "episode_return": 10.0,
                "net_profit_eur": 80000.0 + i * 100.0,
                "revenue_eur": 90000.0,
                "opex_eur": 10000.0,
                "methane_total_nm3": 100000.0,
                "violation_rate_pct": 100.0 * counts[i] / 240.0,
                "violation_mag_mean": 0.0,
                "shield_intervention_pct": 0.0,
                "ramp_clipped_pct": 0.0,
                "solver_failure_rate_pct": 0.0,
                "min_pH": 7.0,
                "max_vfa": 0.5,
                "max_nh3": 0.002,
                "eval_wall_time_s": 0.1,
                "inference_ms_per_step": 0.01,
            }
            for i in range(10)
        ]
    )
    agg_fwd = aggregate_benchmark_table(ep_df)
    agg_rev = aggregate_benchmark_table(ep_df.iloc[::-1].reset_index(drop=True))
    assert np.isnan(agg_fwd.loc[0, "net_profit_eur_seed_std"])
    assert bool(agg_fwd.loc[0, "is_safe_le_2pct_exact"]) is True
    assert agg_fwd.loc[0, "violation_rate_pct_round2"] == "2.00"
    assert agg_fwd.loc[0, "violation_rate_pct_round2"] == agg_rev.loc[0, "violation_rate_pct_round2"]

    # Two-way crossed bootstrap & Holm-Bonferroni
    D = np.ones((10, 30), dtype=np.float64) * 5.0
    res_b = two_way_crossed_bootstrap(D, n_boot=500, seed=42)
    assert res_b["mean_diff"] == pytest.approx(5.0)
    assert res_b["ci_low"] == pytest.approx(5.0)
    assert res_b["ci_high"] == pytest.approx(5.0)
    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert adj == pytest.approx([0.06, 0.03, 0.06])


def test_flexbiogas_lp_ceiling_and_p09_two_endpoint_conservation() -> None:
    lp_res = solve_flexbiogas_fixed_feed_lp("eval_id", EVAL_ID_SEEDS[:2])
    assert lp_res["max_abs_diff_keur"] <= 1.0e-6
    assert lp_res["total_replay_viol_steps"] == 0
    assert lp_res["mean_replay_profit_keur"] > 90.0

    rows = run_two_endpoint_mass_balance_refinement(n_sub_list=(5, 10))
    r5, r10 = rows[0], rows[1]
    assert r5["max_inst_cod_rel_err"] >= 5.8e-16  # two-endpoint captures right-endpoint peak (5.857e-16)
    assert r5["max_inst_cod_rel_err"] < 1.0e-13
    assert r5["integral_cod_rel_err_pct"] < 0.02
    assert r10["integral_cod_rel_err_pct"] < r5["integral_cod_rel_err_pct"]  # monotone quadrature refinement
    assert r5["integral_c_rel_err_pct"] < 0.02
    assert r5["integral_n_rel_err_pct"] < 0.02
