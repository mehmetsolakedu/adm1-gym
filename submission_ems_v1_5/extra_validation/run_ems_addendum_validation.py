#!/usr/bin/env python3
"""Reproducible addendum numerical validation for Environmental Modelling & Software.

Runs WITHOUT modifying any archived files in `results/` or `adm1_gym/`:
  1. Single-threaded SDIRK4(3) tolerance-sensitivity sweep (1e-4/1e-6, 1e-5/1e-7, 1e-6/1e-8)
     on a 20-day dynamic organic shock trajectory vs high-precision SciPy Radau (1e-10/1e-12).
  2. Instantaneous and dynamic integral COD, Carbon (C), and Nitrogen (N) mass-balance
     conservation across three trapezoidal quadrature resolutions (dt_sub = 0.05, 0.025, 0.0125 d).
  3. Runtime dependency inventory and automated pytest (27/27) execution snapshot.
  4. Reproducible learning-curve sample-efficiency metrics from archived `results/learning_curves.csv`.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import gymnasium
import numba
import numpy as np
import pandas as pd
import scipy
import stable_baselines3
import torch

from adm1_gym.model import (
    ADM1Params,
    ADM1Solver,
    BSM2_INFLUENT,
    BSM2_INITIAL_STATE,
    BSM2_Q_IN,
    DEFAULT_PARAMS,
    adm1_rhs_numpy,
    compute_cod_balance,
    compute_observables,
)
from adm1_gym.model.params import COD_LIQUID_INDICES

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent


def _carbon_weights(p: ADM1Params) -> tuple[np.ndarray, np.ndarray]:
    """Liquid (26-element) and gas (3-element) molar carbon content per state unit [kmol C / unit]."""
    w_liq = np.zeros(26, dtype=np.float64)
    w_liq[0] = p.C_su
    w_liq[1] = p.C_aa
    w_liq[2] = p.C_fa
    w_liq[3] = p.C_va
    w_liq[4] = p.C_bu
    w_liq[5] = p.C_pro
    w_liq[6] = p.C_ac
    w_liq[8] = p.C_ch4
    w_liq[9] = 1.0  # S_IC [kmol C/m3]
    w_liq[11] = p.C_sI
    w_liq[12] = p.C_xc
    w_liq[13] = p.C_ch
    w_liq[14] = p.C_pr
    w_liq[15] = p.C_li
    for idx in range(16, 23):
        w_liq[idx] = p.C_bac
    w_liq[23] = p.C_xI
    # Gas states [32: S_gas_h2, 33: S_gas_ch4 (kg COD/m3), 34: S_gas_co2 (kmol C/m3)]
    w_gas = np.array([0.0, p.C_ch4, 1.0], dtype=np.float64)
    return w_liq, w_gas


def _nitrogen_weights(p: ADM1Params) -> np.ndarray:
    """Liquid (26-element) molar nitrogen content per state unit [kmol N / unit]."""
    w_liq = np.zeros(26, dtype=np.float64)
    w_liq[1] = p.N_aa
    w_liq[10] = 1.0  # S_IN [kmol N/m3]
    w_liq[11] = p.N_I
    w_liq[12] = p.N_xc
    w_liq[14] = p.N_aa  # X_pr has same N content as S_aa in Rosen & Jeppsson (2006)
    for idx in range(16, 23):
        w_liq[idx] = p.N_bac
    w_liq[23] = p.N_I
    return w_liq


def compute_cn_balances(
    y: np.ndarray,
    dy: np.ndarray,
    q_in: float,
    influent: np.ndarray,
    p: ADM1Params = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute instantaneous Carbon and Nitrogen conservation residuals [kmol/d]."""
    w_c_liq, w_c_gas = _carbon_weights(p)
    w_n_liq = _nitrogen_weights(p)
    obs = compute_observables(y, p)
    q_gas_head = obs["q_gas_head"]

    # Carbon
    c_in = float(np.dot(w_c_liq, influent))
    c_liq = float(np.dot(w_c_liq, y[:26]))
    c_gas = float(np.dot(w_c_gas, y[32:35]))
    d_c_accum = p.V_liq * float(np.dot(w_c_liq, dy[:26])) + p.V_gas * float(np.dot(w_c_gas, dy[32:35]))
    c_in_flux = q_in * c_in
    c_out_flux = q_in * c_liq + q_gas_head * c_gas
    c_rel = abs(d_c_accum - (c_in_flux - c_out_flux)) / max(c_in_flux, 1.0e-12)

    # Nitrogen (liquid phase only; no volatile N2/NH3 stripping in BSM2-ADM1)
    n_in = float(np.dot(w_n_liq, influent))
    n_liq = float(np.dot(w_n_liq, y[:26]))
    d_n_accum = p.V_liq * float(np.dot(w_n_liq, dy[:26]))
    n_in_flux = q_in * n_in
    n_out_flux = q_in * n_liq
    n_rel = abs(d_n_accum - (n_in_flux - n_out_flux)) / max(n_in_flux, 1.0e-12)

    return {
        "c_in_flux_kmol_d": c_in_flux,
        "c_out_flux_kmol_d": c_out_flux,
        "c_rel_err": c_rel,
        "n_in_flux_kmol_d": n_in_flux,
        "n_out_flux_kmol_d": n_out_flux,
        "n_rel_err": n_rel,
    }


def _shock_profile_100d() -> tuple[np.ndarray, np.ndarray]:
    """Identical 100-day (400-step) dynamic shock profile from `adm1_gym.evaluation.validation`."""
    n_steps = 400
    q_seq = np.array([BSM2_Q_IN * (1.0 + 0.30 * np.sin(2.0 * np.pi * k / 28.0)) for k in range(n_steps)])
    inf_seq = np.tile(BSM2_INFLUENT, (n_steps, 1))
    inf_seq[120:148, 0] += 15.0
    inf_seq[120:148, 13] += 40.0
    inf_seq[120:148, 15] += 15.0
    inf_seq[120:148, 24] = 0.020
    inf_seq[120:148, 25] = 0.045
    return q_seq, inf_seq


def run_tolerance_sensitivity() -> tuple[pd.DataFrame, dict[str, float]]:
    """Measure single-threaded post-warmup SDIRK4(3) sensitivity across tolerances on 20-day shock (k=100..179)."""
    q_seq, inf_seq = _shock_profile_100d()
    k_start, k_end = 100, 180
    n_steps = k_end - k_start
    dt = 0.25

    # Warm up JIT
    s_warm = ADM1Solver(backend="numba_sdirk4", rtol=1e-6, atol=1e-8)
    _ = s_warm.step(BSM2_INITIAL_STATE, dt, BSM2_Q_IN, BSM2_INFLUENT)

    # Gold reference trajectory
    s_gold = ADM1Solver(backend="scipy_radau", rtol=1e-10, atol=1e-12)
    y_gold = np.zeros((n_steps + 1, 35), dtype=np.float64)
    y_gold[0] = BSM2_INITIAL_STATE.copy()
    for i, k in enumerate(range(k_start, k_end)):
        r = s_gold.step(y_gold[i], dt, float(q_seq[k]), inf_seq[k])
        assert r.success
        y_gold[i + 1] = r.state

    rows = []
    for rtol, atol in [(1e-4, 1e-6), (1e-5, 1e-7), (1e-6, 1e-8)]:
        solver = ADM1Solver(backend="numba_sdirk4", rtol=rtol, atol=atol)
        y_traj = np.zeros((n_steps + 1, 35), dtype=np.float64)
        y_traj[0] = BSM2_INITIAL_STATE.copy()
        nsteps_tot = 0
        nfev_tot = 0
        fails = 0
        t0 = time.perf_counter()
        for i, k in enumerate(range(k_start, k_end)):
            r = solver.step(y_traj[i], dt, float(q_seq[k]), inf_seq[k])
            nsteps_tot += r.nsteps
            nfev_tot += r.nfev
            if not r.success:
                fails += 1
            y_traj[i + 1] = r.state
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        max_abs = float(np.max(np.abs(y_traj - y_gold)))
        max_rel = float(np.max(np.abs(y_traj - y_gold) / np.maximum(np.abs(y_gold), 1e-10)))
        rows.append(
            {
                "rtol": rtol,
                "atol": atol,
                "n_control_steps": n_steps,
                "wall_time_ms": elapsed_ms,
                "ms_per_step": elapsed_ms / n_steps,
                "internal_steps": nsteps_tot,
                "rhs_evals": nfev_tot,
                "failed_control_steps": fails,
                "max_abs_err_vs_gold": max_abs,
                "max_rel_err_vs_gold": max_rel,
            }
        )

    df = pd.DataFrame(rows)
    t_def = float(df.loc[df["rtol"] == 1e-6, "wall_time_ms"].iloc[0])
    e_def = float(df.loc[df["rtol"] == 1e-6, "max_rel_err_vs_gold"].iloc[0])
    t_mid = float(df.loc[df["rtol"] == 1e-5, "wall_time_ms"].iloc[0])
    e_mid = float(df.loc[df["rtol"] == 1e-5, "max_rel_err_vs_gold"].iloc[0])
    t_loose = float(df.loc[df["rtol"] == 1e-4, "wall_time_ms"].iloc[0])
    e_loose = float(df.loc[df["rtol"] == 1e-4, "max_rel_err_vs_gold"].iloc[0])
    summary = {
        "loose_vs_default_slowdown_factor": t_loose / t_def,
        "mid_vs_default_slowdown_factor": t_mid / t_def,
        "loose_vs_default_rel_err_ratio": e_loose / max(e_def, 1e-16),
        "mid_vs_default_rel_err_ratio": e_mid / max(e_def, 1e-16),
        "loose_failed_steps": int(df.loc[df["rtol"] == 1e-4, "failed_control_steps"].iloc[0]),
    }
    return df, summary


def run_mass_balance_refinement() -> pd.DataFrame:
    """Measure instantaneous & 20-day integral COD, C, and N closure across 3 quadrature resolutions."""
    q_seq, inf_seq = _shock_profile_100d()
    w_c_liq, w_c_gas = _carbon_weights(DEFAULT_PARAMS)
    w_n_liq = _nitrogen_weights(DEFAULT_PARAMS)

    rows = []
    for n_sub in (5, 10, 20):
        dt_sub = 0.25 / n_sub
        s_fine = ADM1Solver(backend="numba_sdirk4", rtol=1e-8, atol=1e-10)
        y_cur = BSM2_INITIAL_STATE.copy()

        cod_start = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(y_cur[32] + y_cur[33])
        c_start = DEFAULT_PARAMS.V_liq * float(np.dot(w_c_liq, y_cur[:26])) + DEFAULT_PARAMS.V_gas * float(np.dot(w_c_gas, y_cur[32:35]))
        n_start = DEFAULT_PARAMS.V_liq * float(np.dot(w_n_liq, y_cur[:26]))

        max_inst_cod = 0.0
        max_inst_c = 0.0
        max_inst_n = 0.0
        cod_in_int = cod_out_int = 0.0
        c_in_int = c_out_int = 0.0
        n_in_int = n_out_int = 0.0

        for k in range(100, 180):
            q_k = float(q_seq[k])
            inf_k = inf_seq[k]
            for _ in range(n_sub):
                dy0 = adm1_rhs_numpy(0.0, y_cur, q_k, inf_k, DEFAULT_PARAMS)
                b_cod0 = compute_cod_balance(y_cur, dy0, q_k, inf_k, DEFAULT_PARAMS)
                b_cn0 = compute_cn_balances(y_cur, dy0, q_k, inf_k, DEFAULT_PARAMS)
                max_inst_cod = max(max_inst_cod, b_cod0["cod_relative_error"])
                max_inst_c = max(max_inst_c, b_cn0["c_rel_err"])
                max_inst_n = max(max_inst_n, b_cn0["n_rel_err"])

                r_sub = s_fine.step(y_cur, dt_sub, q_k, inf_k)
                assert r_sub.success
                y_nxt = r_sub.state

                dy1 = adm1_rhs_numpy(0.0, y_nxt, q_k, inf_k, DEFAULT_PARAMS)
                b_cod1 = compute_cod_balance(y_nxt, dy1, q_k, inf_k, DEFAULT_PARAMS)
                b_cn1 = compute_cn_balances(y_nxt, dy1, q_k, inf_k, DEFAULT_PARAMS)

                cod_in_int += 0.5 * (b_cod0["cod_in_flux_kg_d"] + b_cod1["cod_in_flux_kg_d"]) * dt_sub
                cod_out_int += 0.5 * (b_cod0["cod_out_flux_kg_d"] + b_cod1["cod_out_flux_kg_d"]) * dt_sub
                c_in_int += 0.5 * (b_cn0["c_in_flux_kmol_d"] + b_cn1["c_in_flux_kmol_d"]) * dt_sub
                c_out_int += 0.5 * (b_cn0["c_out_flux_kmol_d"] + b_cn1["c_out_flux_kmol_d"]) * dt_sub
                n_in_int += 0.5 * (b_cn0["n_in_flux_kmol_d"] + b_cn1["n_in_flux_kmol_d"]) * dt_sub
                n_out_int += 0.5 * (b_cn0["n_out_flux_kmol_d"] + b_cn1["n_out_flux_kmol_d"]) * dt_sub
                y_cur = y_nxt

        cod_end = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(y_cur[32] + y_cur[33])
        c_end = DEFAULT_PARAMS.V_liq * float(np.dot(w_c_liq, y_cur[:26])) + DEFAULT_PARAMS.V_gas * float(np.dot(w_c_gas, y_cur[32:35]))
        n_end = DEFAULT_PARAMS.V_liq * float(np.dot(w_n_liq, y_cur[:26]))

        rows.append(
            {
                "n_sub": n_sub,
                "dt_sub_days": dt_sub,
                "max_inst_cod_rel_err": max_inst_cod,
                "max_inst_c_rel_err": max_inst_c,
                "max_inst_n_rel_err": max_inst_n,
                "integral_cod_rel_err_pct": 100.0 * abs((cod_end - cod_start) - (cod_in_int - cod_out_int)) / max(cod_in_int, 1e-12),
                "integral_c_rel_err_pct": 100.0 * abs((c_end - c_start) - (c_in_int - c_out_int)) / max(c_in_int, 1e-12),
                "integral_n_rel_err_pct": 100.0 * abs((n_end - n_start) - (n_in_int - n_out_int)) / max(n_in_int, 1e-12),
            }
        )
    return pd.DataFrame(rows)


def run_learning_curve_metrics() -> dict[str, object]:
    """Compute transparent, criterion-defined sample-efficiency statistics from archived learning_curves.csv."""
    lc = pd.read_csv(ROOT / "results/learning_curves.csv")
    out: dict[str, object] = {"criterion_95pct_final_mean_profit_persistent": {}, "start_vs_end_train_violation_pct": {}}
    for sc in ["OLRShock-v0", "FlexBiogas-v0", "CoDigestionAmmonia-v0", "DelayedVFA-v0"]:
        sc_steps: dict[str, float | None] = {}
        sc_viols: dict[str, dict[str, float]] = {}
        for ctrl in ["PPO", "SAC", "TD3", "PPO-Lag", "SAC-Shield"]:
            sub = lc[(lc["scenario"] == sc) & (lc["controller"] == ctrl)]
            mean_p = sub.groupby("env_steps")["mean_ep_profit_eur"].mean().sort_index()
            mean_v = sub.groupby("env_steps")["mean_viol_rate_pct"].mean().sort_index()
            final_p = float(mean_p.iloc[-1])
            thresh = 0.95 * final_p
            vals = mean_p.values
            steps = mean_p.index.values
            hit_step = None
            for idx in range(len(vals)):
                if np.all(vals[idx:] >= thresh):
                    hit_step = float(steps[idx])
                    break
            sc_steps[ctrl] = hit_step
            sc_viols[ctrl] = {
                "step_2400": float(mean_v.iloc[0]),
                "step_48000": float(mean_v.iloc[-1]),
            }
        out["criterion_95pct_final_mean_profit_persistent"][sc] = {
            "steps_to_95pct_persistent": sc_steps,
            "ppo_over_sac_ratio": (sc_steps["PPO"] / sc_steps["SAC"]) if (sc_steps["PPO"] and sc_steps["SAC"]) else None,
            "ppolag_over_sacshield_ratio": (sc_steps["PPO-Lag"] / sc_steps["SAC-Shield"]) if (sc_steps["PPO-Lag"] and sc_steps["SAC-Shield"]) else None,
        }
        out["start_vs_end_train_violation_pct"][sc] = sc_viols
    return out


def run_runtime_and_pytest() -> dict[str, object]:
    """Record exact dependency versions and live pytest execution output."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "packages": {
            "gymnasium": gymnasium.__version__,
            "numpy": numpy.__version__ if "numpy" in globals() else np.__version__,
            "scipy": scipy.__version__,
            "numba": numba.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "pandas": pd.__version__,
        },
        "pytest_returncode": proc.returncode,
        "pytest_wall_time_s": round(elapsed, 2),
        "pytest_summary_line": [l for l in proc.stdout.splitlines() if l.strip()][-1] if proc.stdout.strip() else "",
    }


def main() -> None:
    tol_df, tol_sum = run_tolerance_sensitivity()
    mb_df = run_mass_balance_refinement()
    lc_stats = run_learning_curve_metrics()
    rt_info = run_runtime_and_pytest()

    tol_df.to_csv(OUT_DIR / "tolerance_sensitivity.csv", index=False)
    mb_df.to_csv(OUT_DIR / "mass_balance_refinement.csv", index=False)
    (OUT_DIR / "runtime_and_tests.json").write_text(json.dumps(rt_info, indent=2))
    (OUT_DIR / "learning_curve_audit_stats.json").write_text(json.dumps(lc_stats, indent=2))

    report = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "single_threaded": True,
        "tolerance_sensitivity_summary": tol_sum,
        "tolerance_sensitivity_rows": tol_df.to_dict(orient="records"),
        "mass_balance_refinement_rows": mb_df.to_dict(orient="records"),
    }
    (OUT_DIR / "ems_addendum_validation.json").write_text(json.dumps(report, indent=2))
    print("=== TOLERANCE SENSITIVITY ===")
    print(tol_df.to_string(index=False))
    print("Summary:", json.dumps(tol_sum, indent=2))
    print("\n=== MASS BALANCE REFINEMENT (COD / C / N) ===")
    print(mb_df.to_string(index=False))
    print("\n=== RUNTIME & PYTEST ===")
    print(json.dumps(rt_info, indent=2))
    print("\n=== LEARNING CURVE 95% PERSISTENT THRESHOLD ===")
    print(json.dumps(lc_stats["criterion_95pct_final_mean_profit_persistent"], indent=2))


if __name__ == "__main__":
    main()
