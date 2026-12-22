"""Self-contained P09 two-endpoint COD, Carbon, and Nitrogen conservation verification.

Worktree-standalone module (zero dependency on untracked submission artifacts).
Evaluates instantaneous COD, C, and N conservation residuals at BOTH sub-step endpoints
(`y_cur` and `y_nxt`) and 20-day trapezoidal integral closure across `n_sub in (5, 10, 20)`.
"""

from __future__ import annotations

from typing import Any
import numpy as np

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


def carbon_weights(p: ADM1Params = DEFAULT_PARAMS) -> tuple[np.ndarray, np.ndarray]:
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
    w_gas = np.array([0.0, p.C_ch4, 1.0], dtype=np.float64)
    return w_liq, w_gas


def nitrogen_weights(p: ADM1Params = DEFAULT_PARAMS) -> np.ndarray:
    """Liquid (26-element) molar nitrogen content per state unit [kmol N / unit]."""
    w_liq = np.zeros(26, dtype=np.float64)
    w_liq[1] = p.N_aa
    w_liq[10] = 1.0  # S_IN [kmol N/m3]
    w_liq[11] = p.N_I
    w_liq[12] = p.N_xc
    w_liq[14] = p.N_aa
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
    w_c_liq, w_c_gas = carbon_weights(p)
    w_n_liq = nitrogen_weights(p)
    obs = compute_observables(y, p)
    q_gas_head = obs["q_gas_head"]

    c_in = float(np.dot(w_c_liq, influent))
    c_liq = float(np.dot(w_c_liq, y[:26]))
    c_gas = float(np.dot(w_c_gas, y[32:35]))
    d_c_accum = p.V_liq * float(np.dot(w_c_liq, dy[:26])) + p.V_gas * float(np.dot(w_c_gas, dy[32:35]))
    c_in_flux = q_in * c_in
    c_out_flux = q_in * c_liq + q_gas_head * c_gas
    c_rel = abs(d_c_accum - (c_in_flux - c_out_flux)) / max(c_in_flux, 1.0e-12)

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
    n_steps = 400
    q_seq = np.array([BSM2_Q_IN * (1.0 + 0.30 * np.sin(2.0 * np.pi * k / 28.0)) for k in range(n_steps)])
    inf_seq = np.tile(BSM2_INFLUENT, (n_steps, 1))
    inf_seq[120:148, 0] += 15.0
    inf_seq[120:148, 13] += 40.0
    inf_seq[120:148, 15] += 15.0
    inf_seq[120:148, 24] = 0.020
    inf_seq[120:148, 25] = 0.045
    return q_seq, inf_seq


def run_two_endpoint_mass_balance_refinement(
    n_sub_list: tuple[int, ...] = (5, 10, 20),
) -> list[dict[str, Any]]:
    """Measure two-endpoint instantaneous & 20-day integral COD, C, and N conservation (P09 fix)."""
    q_seq, inf_seq = _shock_profile_100d()
    w_c_liq, w_c_gas = carbon_weights(DEFAULT_PARAMS)
    w_n_liq = nitrogen_weights(DEFAULT_PARAMS)

    rows: list[dict[str, Any]] = []
    for n_sub in n_sub_list:
        dt_sub = 0.25 / float(n_sub)
        s_fine = ADM1Solver(backend="numba_sdirk4", rtol=1e-8, atol=1e-10)
        y_cur = BSM2_INITIAL_STATE.copy()

        cod_start = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(
            y_cur[32] + y_cur[33]
        )
        c_start = DEFAULT_PARAMS.V_liq * float(np.dot(w_c_liq, y_cur[:26])) + DEFAULT_PARAMS.V_gas * float(
            np.dot(w_c_gas, y_cur[32:35])
        )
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

                r_sub = s_fine.step(y_cur, dt_sub, q_k, inf_k)
                if not r_sub.success:
                    raise RuntimeError(f"Sub-step failed at k={k}, n_sub={n_sub}: {r_sub.error_msg}")
                y_nxt = r_sub.state

                dy1 = adm1_rhs_numpy(0.0, y_nxt, q_k, inf_k, DEFAULT_PARAMS)
                b_cod1 = compute_cod_balance(y_nxt, dy1, q_k, inf_k, DEFAULT_PARAMS)
                b_cn1 = compute_cn_balances(y_nxt, dy1, q_k, inf_k, DEFAULT_PARAMS)

                # P09 fix: sample BOTH left (y_cur) and right (y_nxt) endpoints
                max_inst_cod = max(max_inst_cod, b_cod0["cod_relative_error"], b_cod1["cod_relative_error"])
                max_inst_c = max(max_inst_c, b_cn0["c_rel_err"], b_cn1["c_rel_err"])
                max_inst_n = max(max_inst_n, b_cn0["n_rel_err"], b_cn1["n_rel_err"])

                cod_in_int += 0.5 * (b_cod0["cod_in_flux_kg_d"] + b_cod1["cod_in_flux_kg_d"]) * dt_sub
                cod_out_int += 0.5 * (b_cod0["cod_out_flux_kg_d"] + b_cod1["cod_out_flux_kg_d"]) * dt_sub
                c_in_int += 0.5 * (b_cn0["c_in_flux_kmol_d"] + b_cn1["c_in_flux_kmol_d"]) * dt_sub
                c_out_int += 0.5 * (b_cn0["c_out_flux_kmol_d"] + b_cn1["c_out_flux_kmol_d"]) * dt_sub
                n_in_int += 0.5 * (b_cn0["n_in_flux_kmol_d"] + b_cn1["n_in_flux_kmol_d"]) * dt_sub
                n_out_int += 0.5 * (b_cn0["n_out_flux_kmol_d"] + b_cn1["n_out_flux_kmol_d"]) * dt_sub
                y_cur = y_nxt

        cod_end = DEFAULT_PARAMS.V_liq * float(np.sum(y_cur[list(COD_LIQUID_INDICES)])) + DEFAULT_PARAMS.V_gas * float(
            y_cur[32] + y_cur[33]
        )
        c_end = DEFAULT_PARAMS.V_liq * float(np.dot(w_c_liq, y_cur[:26])) + DEFAULT_PARAMS.V_gas * float(
            np.dot(w_c_gas, y_cur[32:35])
        )
        n_end = DEFAULT_PARAMS.V_liq * float(np.dot(w_n_liq, y_cur[:26]))

        rows.append(
            {
                "n_sub": int(n_sub),
                "dt_sub_days": float(dt_sub),
                "max_inst_cod_rel_err": float(max_inst_cod),
                "max_inst_c_rel_err": float(max_inst_c),
                "max_inst_n_rel_err": float(max_inst_n),
                "integral_cod_rel_err_pct": 100.0
                * abs((cod_end - cod_start) - (cod_in_int - cod_out_int))
                / max(cod_in_int, 1e-12),
                "integral_c_rel_err_pct": 100.0
                * abs((c_end - c_start) - (c_in_int - c_out_int))
                / max(c_in_int, 1e-12),
                "integral_n_rel_err_pct": 100.0
                * abs((n_end - n_start) - (n_in_int - n_out_int))
                / max(n_in_int, 1e-12),
            }
        )
    return rows
