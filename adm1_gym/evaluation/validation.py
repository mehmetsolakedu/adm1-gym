"""Numerical and physical validation suite for BSM2-ADM1 in ADM1-Gym.

Verifies:
  1. 200-day BSM2-ADM1 steady-state accuracy vs Rosen & Jeppsson (2006) / Sadrimajd et al. (2021).
  2. Instantaneous and dynamic integral COD mass conservation.
  3. 100-day (400-step) dynamic solver speed & cross-backend accuracy (Numba SDIRK4 vs SciPy BDF/Radau/LSODA).
  4. Extreme stiff-ODE stress suite and explicit failure-reporting integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from adm1_gym.model import (
    ADM1Solver,
    BSM2_INFLUENT,
    BSM2_INITIAL_STATE,
    BSM2_Q_IN,
    BSM2_STEADY_STATE_REF,
    DEFAULT_PARAMS,
    STATE_NAMES,
    adm1_rhs_numpy,
    compute_cod_balance,
    compute_observables,
)
from adm1_gym.model.params import COD_LIQUID_INDICES


def validate_bsm2_steady_state() -> tuple[pd.DataFrame, dict[str, float]]:
    """Run 200-day BSM2 constant-influent steady-state check on both SciPy Radau and Numba SDIRK4."""
    s_ref = ADM1Solver(backend="scipy_radau", rtol=1e-10, atol=1e-12)
    s_fast = ADM1Solver(backend="numba_sdirk4", rtol=1e-9, atol=1e-11, max_steps=10000)

    # Warm up JIT
    _ = s_fast.step(BSM2_INITIAL_STATE, 0.25, BSM2_Q_IN, BSM2_INFLUENT)
    s_fast.reset_stats()

    res_ref = s_ref.step(BSM2_INITIAL_STATE, 200.0, BSM2_Q_IN, BSM2_INFLUENT)
    res_fast = s_fast.step(BSM2_INITIAL_STATE, 200.0, BSM2_Q_IN, BSM2_INFLUENT)
    assert res_ref.success and res_fast.success

    obs_ref = compute_observables(res_ref.state)
    obs_fast = compute_observables(res_fast.state)

    rows = []
    for i, name in enumerate(STATE_NAMES):
        bsm2_val = BSM2_STEADY_STATE_REF[name]
        v_ref = float(res_ref.state[i])
        v_fast = float(res_fast.state[i])
        rows.append(
            {
                "state": name,
                "bsm2_ref": bsm2_val,
                "scipy_radau": v_ref,
                "numba_sdirk4": v_fast,
                "abs_err_radau": abs(v_ref - bsm2_val),
                "rel_err_radau": abs(v_ref - bsm2_val) / max(abs(bsm2_val), 1e-15),
                "abs_err_sdirk4": abs(v_fast - bsm2_val),
                "rel_err_sdirk4": abs(v_fast - bsm2_val) / max(abs(bsm2_val), 1e-15),
                "backend_diff": abs(v_fast - v_ref),
            }
        )
    for k in ("S_H_ion", "S_co2", "S_nh4_ion"):
        bsm2_val = BSM2_STEADY_STATE_REF[k]
        v_ref = float(obs_ref[k])
        v_fast = float(obs_fast[k])
        rows.append(
            {
                "state": k,
                "bsm2_ref": bsm2_val,
                "scipy_radau": v_ref,
                "numba_sdirk4": v_fast,
                "abs_err_radau": abs(v_ref - bsm2_val),
                "rel_err_radau": abs(v_ref - bsm2_val) / max(abs(bsm2_val), 1e-15),
                "abs_err_sdirk4": abs(v_fast - bsm2_val),
                "rel_err_sdirk4": abs(v_fast - bsm2_val) / max(abs(bsm2_val), 1e-15),
                "backend_diff": abs(v_fast - v_ref),
            }
        )

    df = pd.DataFrame(rows)
    dy_ss = adm1_rhs_numpy(200.0, res_fast.state, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)
    cod_ss = compute_cod_balance(res_fast.state, dy_ss, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)

    summary = {
        "max_abs_err_vs_bsm2_radau": float(df["abs_err_radau"].max()),
        "max_rel_err_vs_bsm2_radau": float(df["rel_err_radau"].max()),
        "max_abs_err_vs_bsm2_sdirk4": float(df["abs_err_sdirk4"].max()),
        "max_rel_err_vs_bsm2_sdirk4": float(df["rel_err_sdirk4"].max()),
        "max_backend_diff_200d": float(df["backend_diff"].max()),
        "ss_pH": float(obs_fast["pH"]),
        "ss_vfa_tot_kg_cod_m3": float(obs_fast["vfa_tot"]),
        "ss_q_gas_atm_m3_d": float(obs_fast["q_gas"]),
        "ss_q_ch4_stp_nm3_d": float(obs_fast["q_ch4_stp"]),
        "ss_y_ch4_dry": float(obs_fast["y_ch4"]),
        "ss_S_nh3_kmol_m3": float(obs_fast["S_nh3"]),
        "ss_cod_rel_residual": float(cod_ss["cod_relative_error"]),
        "time_200d_radau_ms": float(res_ref.wall_time_s * 1000.0),
        "time_200d_sdirk4_ms": float(res_fast.wall_time_s * 1000.0),
    }
    return df, summary


def validate_dynamic_cod_and_backends() -> tuple[pd.DataFrame, dict[str, float]]:
    """Benchmark all 4 solver backends over a 100-day (400-step) dynamic shock episode + integral COD check."""
    n_steps = 400
    dt = 0.25
    q_seq = np.array([BSM2_Q_IN * (1.0 + 0.30 * np.sin(2.0 * np.pi * k / 28.0)) for k in range(n_steps)])
    inf_seq = np.tile(BSM2_INFLUENT, (n_steps, 1))
    inf_seq[120:148, 0] += 15.0   # S_su shock
    inf_seq[120:148, 13] += 40.0  # X_ch shock
    inf_seq[120:148, 15] += 15.0  # X_li shock
    inf_seq[120:148, 24] = 0.020
    inf_seq[120:148, 25] = 0.045

    # High-precision gold-standard reference trajectory (SciPy Radau rtol=1e-10, atol=1e-12)
    s_gold = ADM1Solver(backend="scipy_radau", rtol=1e-10, atol=1e-12)
    y_gold_traj = np.zeros((n_steps + 1, 35), dtype=np.float64)
    y_gold_traj[0] = BSM2_INITIAL_STATE.copy()
    t0 = time.perf_counter()
    for k in range(n_steps):
        r = s_gold.step(y_gold_traj[k], dt, float(q_seq[k]), inf_seq[k])
        assert r.success
        y_gold_traj[k + 1] = r.state
    t_gold = time.perf_counter() - t0

    # Instantaneous + cumulative integral COD balance along fine sub-grid (dt_fine = 0.025 d over 20 days of shock)
    s_fine = ADM1Solver(backend="numba_sdirk4", rtol=1e-8, atol=1e-10)
    y_cur = BSM2_INITIAL_STATE.copy()
    max_inst_cod_rel = 0.0
    cod_in_int = 0.0
    cod_out_int = 0.0
    cod_sys_start = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(y_cur[32] + y_cur[33])
    dt_sub = 0.025
    n_sub = 10
    for k in range(100, 180):  # 20 days spanning the shock peak
        q_k = float(q_seq[k])
        inf_k = inf_seq[k]
        for _ in range(n_sub):
            dy0 = adm1_rhs_numpy(0.0, y_cur, q_k, inf_k, DEFAULT_PARAMS)
            c0 = compute_cod_balance(y_cur, dy0, q_k, inf_k, DEFAULT_PARAMS)
            max_inst_cod_rel = max(max_inst_cod_rel, c0["cod_relative_error"])
            r_sub = s_fine.step(y_cur, dt_sub, q_k, inf_k)
            assert r_sub.success
            y_nxt = r_sub.state
            dy1 = adm1_rhs_numpy(0.0, y_nxt, q_k, inf_k, DEFAULT_PARAMS)
            c1 = compute_cod_balance(y_nxt, dy1, q_k, inf_k, DEFAULT_PARAMS)
            cod_in_int += 0.5 * (c0["cod_in_flux_kg_d"] + c1["cod_in_flux_kg_d"]) * dt_sub
            cod_out_int += 0.5 * (c0["cod_out_flux_kg_d"] + c1["cod_out_flux_kg_d"]) * dt_sub
            y_cur = y_nxt
    cod_sys_end = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(y_cur[32] + y_cur[33])
    integral_cod_closure_rel = abs((cod_sys_end - cod_sys_start) - (cod_in_int - cod_out_int)) / max(cod_in_int, 1e-12)

    # Compare all 4 backends at benchmark tolerance (rtol=1e-6, atol=1e-8)
    configs = [
        ("numba_sdirk4", 1e-6, 1e-8),
        ("scipy_bdf", 1e-6, 1e-8),
        ("scipy_radau", 1e-6, 1e-8),
        ("scipy_lsoda", 1e-6, 1e-8),
    ]
    rows = []
    for backend, rtol, atol in configs:
        solver = ADM1Solver(backend=backend, rtol=rtol, atol=atol)  # type: ignore[arg-type]
        if backend == "numba_sdirk4":
            _ = solver.step(BSM2_INITIAL_STATE, dt, BSM2_Q_IN, BSM2_INFLUENT)
            solver.reset_stats()
        y_traj = np.zeros((n_steps + 1, 35), dtype=np.float64)
        y_traj[0] = BSM2_INITIAL_STATE.copy()
        nfev_tot = 0
        t_start = time.perf_counter()
        for k in range(n_steps):
            r = solver.step(y_traj[k], dt, float(q_seq[k]), inf_seq[k])
            nfev_tot += r.nfev
            y_traj[k + 1] = r.state
        elapsed = time.perf_counter() - t_start
        max_abs = float(np.max(np.abs(y_traj - y_gold_traj)))
        max_rel = float(np.max(np.abs(y_traj - y_gold_traj) / np.maximum(np.abs(y_gold_traj), 1e-10)))
        rows.append(
            {
                "backend": backend,
                "rtol": rtol,
                "atol": atol,
                "episode_100d_ms": elapsed * 1000.0,
                "step_ms": elapsed / n_steps * 1000.0,
                "steps_per_sec": n_steps / elapsed,
                "total_nfev": nfev_tot,
                "max_abs_err_vs_gold": max_abs,
                "max_rel_err_vs_gold": max_rel,
                "solver_failure_rate": solver.failure_rate,
            }
        )

    df = pd.DataFrame(rows)
    t_bdf = float(df.loc[df["backend"] == "scipy_bdf", "episode_100d_ms"].iloc[0])
    t_sdirk = float(df.loc[df["backend"] == "numba_sdirk4", "episode_100d_ms"].iloc[0])
    df["speedup_vs_bdf"] = t_bdf / df["episode_100d_ms"]

    summary = {
        "gold_radau_1e10_100d_ms": float(t_gold * 1000.0),
        "sdirk4_100d_ms": t_sdirk,
        "sdirk4_step_ms": float(t_sdirk / n_steps),
        "speedup_sdirk4_vs_scipy_bdf": float(t_bdf / t_sdirk),
        "speedup_sdirk4_vs_gold_radau": float((t_gold * 1000.0) / t_sdirk),
        "max_instantaneous_cod_rel_err": float(max_inst_cod_rel),
        "integral_20d_shock_cod_closure_rel_err": float(integral_cod_closure_rel),
    }
    return df, summary


def validate_stiff_stress_suite(n_trials: int = 500, seed: int = 42) -> dict[str, float]:
    """Stress-test Numba SDIRK4 across aggressive bang-bang flows and 4x acidic/ammonia shocks."""
    rng = np.random.default_rng(seed)
    solver = ADM1Solver(backend="numba_sdirk4", rtol=1e-6, atol=1e-8)
    y = solver.step(BSM2_INITIAL_STATE, 200.0, BSM2_Q_IN, BSM2_INFLUENT).state
    solver.reset_stats()

    min_ph = 14.0
    max_vfa = 0.0
    for k in range(n_trials):
        q = float(rng.uniform(40.0, 320.0))
        inf = BSM2_INFLUENT.copy()
        shock = float(rng.uniform(0.5, 4.0))
        inf[0] += 15.0 * shock
        inf[13] *= shock
        inf[14] *= float(rng.uniform(0.4, 2.5))
        inf[15] *= shock
        inf[24] = float(rng.uniform(0.01, 0.09))
        inf[25] = float(rng.uniform(0.01, 0.08))
        res = solver.step(y, 0.25, q, inf)
        if res.success:
            y = res.state
            o = compute_observables(y)
            min_ph = min(min_ph, o["pH"])
            max_vfa = max(max_vfa, o["vfa_tot"])
        else:
            # Reset on genuine failure and continue counting explicitly
            y = BSM2_INITIAL_STATE.copy()

    # Deliberate failure-detection audit (must NEVER silently succeed)
    bad_nan = solver.step(np.full(35, np.nan), 0.25, 170.0, BSM2_INFLUENT)
    bad_negq = solver.step(BSM2_INITIAL_STATE, 0.25, -50.0, BSM2_INFLUENT)
    s_cap = ADM1Solver(backend="numba_sdirk4", rtol=1e-10, atol=1e-12, max_steps=1)
    bad_cap = s_cap.step(BSM2_INITIAL_STATE, 50.0, 170.0, BSM2_INFLUENT)

    return {
        "stress_trials": int(n_trials),
        "stress_failures": int(solver.total_failures - 2),  # exclude the 2 deliberate bad-input checks
        "stress_failure_rate": float((solver.total_failures - 2) / n_trials),
        "stress_min_pH_reached": float(min_ph),
        "stress_max_vfa_reached": float(max_vfa),
        "deliberate_nan_caught": bool(not bad_nan.success),
        "deliberate_negflow_caught": bool(not bad_negq.success),
        "deliberate_maxsteps_caught": bool(not bad_cap.success),
    }


def run_full_validation(output_dir: str | Path) -> dict[str, object]:
    """Run all validation suites and persist CSV + JSON reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ss_df, ss_summary = validate_bsm2_steady_state()
    dyn_df, dyn_summary = validate_dynamic_cod_and_backends()
    stress_summary = validate_stiff_stress_suite(n_trials=500, seed=42)

    ss_df.to_csv(out / "validation_bsm2_steady_state.csv", index=False)
    dyn_df.to_csv(out / "validation_solver_backends.csv", index=False)

    report = {
        "steady_state": ss_summary,
        "dynamic_and_cod": dyn_summary,
        "stiff_stress": stress_summary,
    }
    (out / "validation_report.json").write_text(json.dumps(report, indent=2))
    return report
