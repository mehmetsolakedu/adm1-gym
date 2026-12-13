"""Pure Python/NumPy Rosen & Jeppsson (2006) BSM2-ADM1 35-ODE formulation.

Provides the auditable reference right-hand side, algebraic state outputs
(pH, biogas flow, gas composition, total VFA, free ammonia), and exact
COD / Carbon / Nitrogen mass-balance diagnostics.
"""

from __future__ import annotations

import numpy as np
from adm1_gym.model.params import ADM1Params, COD_LIQUID_INDICES, DEFAULT_PARAMS


def compute_sh_plus(y: np.ndarray, p: ADM1Params = DEFAULT_PARAMS) -> float:
    """Solve exact charge-balance quadratic for H+ concentration [M]."""
    S_IN = y[10]
    S_cat = y[24]
    S_an = y[25]
    S_va_ion = y[26]
    S_bu_ion = y[27]
    S_pro_ion = y[28]
    S_ac_ion = y[29]
    S_hco3_ion = y[30]
    S_nh3 = y[31]

    S_nh4_ion = S_IN - S_nh3
    phi = (
        S_cat
        + S_nh4_ion
        - S_hco3_ion
        - S_ac_ion / 64.0
        - S_pro_ion / 112.0
        - S_bu_ion / 160.0
        - S_va_ion / 208.0
        - S_an
    )
    return float(-0.5 * phi + 0.5 * np.sqrt(phi * phi + 4.0 * p.K_w))


def compute_observables(y: np.ndarray, p: ADM1Params = DEFAULT_PARAMS) -> dict[str, float]:
    """Compute derived physical & process observables from the 35-state vector."""
    S_H = max(compute_sh_plus(y, p), 1.0e-14)
    pH = float(-np.log10(S_H))

    S_va, S_bu, S_pro, S_ac = y[3], y[4], y[5], y[6]
    vfa_tot = float(S_va + S_bu + S_pro + S_ac)  # kg COD/m3

    S_gas_h2 = max(float(y[32]), 0.0)
    S_gas_ch4 = max(float(y[33]), 0.0)
    S_gas_co2 = max(float(y[34]), 0.0)

    p_gas_h2 = S_gas_h2 * p.R * p.T_op / 16.0
    p_gas_ch4 = S_gas_ch4 * p.R * p.T_op / 64.0
    p_gas_co2 = S_gas_co2 * p.R * p.T_op
    p_gas_h2o = p.p_gas_h2o
    P_gas = p_gas_h2 + p_gas_ch4 + p_gas_co2 + p_gas_h2o

    # BSM2 headspace volumetric flow rate at reactor conditions (P_gas, T_op) [m3/d]
    q_gas_head = max(0.0, p.k_p * (P_gas - p.P_atm))
    # Volumetric wet gas flow expanded to atmospheric pressure P_atm at T_op [m3/d] (BSM2 q_gas output)
    q_gas_atm = q_gas_head * (P_gas / p.P_atm)
    # Standard temperature & pressure (STP: 273.15 K, 1.01325 bar) dry gas flows [Nm3/d]
    p_dry = max(p_gas_h2 + p_gas_ch4 + p_gas_co2, 1.0e-12)
    y_ch4_dry = p_gas_ch4 / p_dry
    y_co2_dry = p_gas_co2 / p_dry
    y_h2_dry = p_gas_h2 / p_dry

    stp_scale = (273.15 / p.T_op) / 1.01325
    q_ch4_stp = q_gas_head * p_gas_ch4 * stp_scale
    q_co2_stp = q_gas_head * p_gas_co2 * stp_scale
    q_h2_stp = q_gas_head * p_gas_h2 * stp_scale
    q_gas_stp = q_ch4_stp + q_co2_stp + q_h2_stp

    # Gas COD mass flux leaving headspace [kg COD/d]: q_gas_head * (S_gas_ch4 + S_gas_h2)
    gas_cod_flux = q_gas_head * (S_gas_ch4 + S_gas_h2)

    return {
        "S_H_ion": S_H,
        "pH": pH,
        "vfa_tot": vfa_tot,
        "S_co2": float(y[9] - y[30]),
        "S_nh4_ion": float(y[10] - y[31]),
        "S_nh3": float(y[31]),
        "alkalinity_hco3": float(y[30]),
        "P_gas": float(P_gas),
        "p_gas_ch4": float(p_gas_ch4),
        "p_gas_co2": float(p_gas_co2),
        "p_gas_h2": float(p_gas_h2),
        "q_gas_head": float(q_gas_head),
        "q_gas": float(q_gas_atm),
        "q_gas_stp": float(q_gas_stp),
        "q_ch4_stp": float(q_ch4_stp),
        "q_co2_stp": float(q_co2_stp),
        "y_ch4": float(y_ch4_dry),
        "y_co2": float(y_co2_dry),
        "y_h2": float(y_h2_dry),
        "gas_cod_flux": float(gas_cod_flux),
    }


def adm1_rhs_numpy(
    t: float,
    y: np.ndarray,
    q_in: float,
    influent: np.ndarray,
    p: ADM1Params = DEFAULT_PARAMS,
) -> np.ndarray:
    """Reference Rosen & Jeppsson (2006) BSM2-ADM1 35-ODE right-hand side."""
    # Unpack states (guard tiny negative numerical jitter inside kinetic denominators only)
    S_su = y[0]
    S_aa = y[1]
    S_fa = y[2]
    S_va = y[3]
    S_bu = y[4]
    S_pro = y[5]
    S_ac = y[6]
    S_h2 = y[7]
    S_ch4 = y[8]
    S_IC = y[9]
    S_IN = y[10]
    S_I = y[11]

    X_xc = y[12]
    X_ch = y[13]
    X_pr = y[14]
    X_li = y[15]
    X_su = y[16]
    X_aa = y[17]
    X_fa = y[18]
    X_c4 = y[19]
    X_pro = y[20]
    X_ac = y[21]
    X_h2 = y[22]
    X_I = y[23]

    S_cat = y[24]
    S_an = y[25]

    S_va_ion = y[26]
    S_bu_ion = y[27]
    S_pro_ion = y[28]
    S_ac_ion = y[29]
    S_hco3_ion = y[30]
    S_nh3 = y[31]

    S_gas_h2 = y[32]
    S_gas_ch4 = y[33]
    S_gas_co2 = y[34]

    # Algebraic charge balance for S_H+
    S_nh4_ion = S_IN - S_nh3
    phi = (
        S_cat
        + S_nh4_ion
        - S_hco3_ion
        - S_ac_ion / 64.0
        - S_pro_ion / 112.0
        - S_bu_ion / 160.0
        - S_va_ion / 208.0
        - S_an
    )
    S_H = -0.5 * phi + 0.5 * np.sqrt(phi * phi + 4.0 * p.K_w)

    # Hill-type pH inhibition (Rosen & Jeppsson 2006, BSM2)
    K_pH_aa = 10.0 ** (-0.5 * (p.pH_LL_aa + p.pH_UL_aa))
    n_aa = 3.0 / (p.pH_UL_aa - p.pH_LL_aa)
    I_pH_aa = (K_pH_aa ** n_aa) / (S_H ** n_aa + K_pH_aa ** n_aa)

    K_pH_ac = 10.0 ** (-0.5 * (p.pH_LL_ac + p.pH_UL_ac))
    n_ac = 3.0 / (p.pH_UL_ac - p.pH_LL_ac)
    I_pH_ac = (K_pH_ac ** n_ac) / (S_H ** n_ac + K_pH_ac ** n_ac)

    K_pH_h2 = 10.0 ** (-0.5 * (p.pH_LL_h2 + p.pH_UL_h2))
    n_h2 = 3.0 / (p.pH_UL_h2 - p.pH_LL_h2)
    I_pH_h2 = (K_pH_h2 ** n_h2) / (S_H ** n_h2 + K_pH_h2 ** n_h2)

    # Other inhibition factors
    I_IN_lim = 1.0 / (1.0 + p.K_S_IN / max(S_IN, 1.0e-12))
    I_h2_fa = 1.0 / (1.0 + max(S_h2, 0.0) / p.K_I_h2_fa)
    I_h2_c4 = 1.0 / (1.0 + max(S_h2, 0.0) / p.K_I_h2_c4)
    I_h2_pro = 1.0 / (1.0 + max(S_h2, 0.0) / p.K_I_h2_pro)
    I_nh3 = 1.0 / (1.0 + max(S_nh3, 0.0) / p.K_I_nh3)

    I_5 = I_pH_aa * I_IN_lim
    I_6 = I_5
    I_7 = I_pH_aa * I_IN_lim * I_h2_fa
    I_8 = I_pH_aa * I_IN_lim * I_h2_c4
    I_9 = I_8
    I_10 = I_pH_aa * I_IN_lim * I_h2_pro
    I_11 = I_pH_ac * I_IN_lim * I_nh3
    I_12 = I_pH_h2 * I_IN_lim

    # Biochemical process rates rho_1 .. rho_19
    rho_1 = p.k_dis * X_xc
    rho_2 = p.k_hyd_ch * X_ch
    rho_3 = p.k_hyd_pr * X_pr
    rho_4 = p.k_hyd_li * X_li

    rho_5 = p.k_m_su * (S_su / (p.K_S_su + S_su)) * X_su * I_5
    rho_6 = p.k_m_aa * (S_aa / (p.K_S_aa + S_aa)) * X_aa * I_6
    rho_7 = p.k_m_fa * (S_fa / (p.K_S_fa + S_fa)) * X_fa * I_7
    S_c4_sum = S_va + S_bu + 1.0e-12
    rho_8 = p.k_m_c4 * (S_va / (p.K_S_c4 + S_va)) * X_c4 * (S_va / S_c4_sum) * I_8
    rho_9 = p.k_m_c4 * (S_bu / (p.K_S_c4 + S_bu)) * X_c4 * (S_bu / S_c4_sum) * I_9
    rho_10 = p.k_m_pro * (S_pro / (p.K_S_pro + S_pro)) * X_pro * I_10
    rho_11 = p.k_m_ac * (S_ac / (p.K_S_ac + S_ac)) * X_ac * I_11
    rho_12 = p.k_m_h2 * (S_h2 / (p.K_S_h2 + S_h2)) * X_h2 * I_12

    rho_13 = p.k_dec_Xsu * X_su
    rho_14 = p.k_dec_Xaa * X_aa
    rho_15 = p.k_dec_Xfa * X_fa
    rho_16 = p.k_dec_Xc4 * X_c4
    rho_17 = p.k_dec_Xpro * X_pro
    rho_18 = p.k_dec_Xac * X_ac
    rho_19 = p.k_dec_Xh2 * X_h2

    # Acid-base rates rho_A_4 .. rho_A_11
    rho_A_4 = p.k_AB_va * (S_va_ion * (p.K_a_va + S_H) - p.K_a_va * S_va)
    rho_A_5 = p.k_AB_bu * (S_bu_ion * (p.K_a_bu + S_H) - p.K_a_bu * S_bu)
    rho_A_6 = p.k_AB_pro * (S_pro_ion * (p.K_a_pro + S_H) - p.K_a_pro * S_pro)
    rho_A_7 = p.k_AB_ac * (S_ac_ion * (p.K_a_ac + S_H) - p.K_a_ac * S_ac)
    rho_A_10 = p.k_AB_co2 * (S_hco3_ion * (p.K_a_co2 + S_H) - p.K_a_co2 * S_IC)
    rho_A_11 = p.k_AB_IN * (S_nh3 * (p.K_a_IN + S_H) - p.K_a_IN * S_IN)

    # Gas phase pressures & liquid-gas mass transfer rates
    p_gas_h2 = S_gas_h2 * p.R * p.T_op / 16.0
    p_gas_ch4 = S_gas_ch4 * p.R * p.T_op / 64.0
    p_gas_co2 = S_gas_co2 * p.R * p.T_op
    P_gas = p_gas_h2 + p_gas_ch4 + p_gas_co2 + p.p_gas_h2o
    q_gas = max(0.0, p.k_p * (P_gas - p.P_atm))

    S_co2 = S_IC - S_hco3_ion
    rho_T_8 = p.k_La * (S_h2 - 16.0 * p.K_H_h2 * p_gas_h2)
    rho_T_9 = p.k_La * (S_ch4 - 64.0 * p.K_H_ch4 * p_gas_ch4)
    rho_T_10 = p.k_La * (S_co2 - p.K_H_co2 * p_gas_co2)

    # Carbon balance stoichiometric coefficients s_1 .. s_13 for S_IC (Rosen & Jeppsson 2006)
    s_1 = -p.C_xc + p.f_sI_xc * p.C_sI + p.f_ch_xc * p.C_ch + p.f_pr_xc * p.C_pr + p.f_li_xc * p.C_li + p.f_xI_xc * p.C_xI
    s_2 = -p.C_ch + p.C_su
    s_3 = -p.C_pr + p.C_aa
    s_4 = -p.C_li + (1.0 - p.f_fa_li) * p.C_su + p.f_fa_li * p.C_fa
    s_5 = -p.C_su + (1.0 - p.Y_su) * (p.f_bu_su * p.C_bu + p.f_pro_su * p.C_pro + p.f_ac_su * p.C_ac) + p.Y_su * p.C_bac
    s_6 = -p.C_aa + (1.0 - p.Y_aa) * (p.f_va_aa * p.C_va + p.f_bu_aa * p.C_bu + p.f_pro_aa * p.C_pro + p.f_ac_aa * p.C_ac) + p.Y_aa * p.C_bac
    s_7 = -p.C_fa + (1.0 - p.Y_fa) * 0.7 * p.C_ac + p.Y_fa * p.C_bac
    s_8 = -p.C_va + (1.0 - p.Y_c4) * 0.54 * p.C_pro + (1.0 - p.Y_c4) * 0.31 * p.C_ac + p.Y_c4 * p.C_bac
    s_9 = -p.C_bu + (1.0 - p.Y_c4) * 0.8 * p.C_ac + p.Y_c4 * p.C_bac
    s_10 = -p.C_pro + (1.0 - p.Y_pro) * 0.57 * p.C_ac + p.Y_pro * p.C_bac
    s_11 = -p.C_ac + (1.0 - p.Y_ac) * p.C_ch4 + p.Y_ac * p.C_bac
    s_12 = (1.0 - p.Y_h2) * p.C_ch4 + p.Y_h2 * p.C_bac
    s_13 = -p.C_bac + p.C_xc

    D = q_in / p.V_liq
    dy = np.empty(35, dtype=np.float64)

    # Soluble states (0..11)
    dy[0] = D * (influent[0] - S_su) + rho_2 + (1.0 - p.f_fa_li) * rho_4 - rho_5
    dy[1] = D * (influent[1] - S_aa) + rho_3 - rho_6
    dy[2] = D * (influent[2] - S_fa) + p.f_fa_li * rho_4 - rho_7
    dy[3] = D * (influent[3] - S_va) + (1.0 - p.Y_aa) * p.f_va_aa * rho_6 - rho_8
    dy[4] = D * (influent[4] - S_bu) + (1.0 - p.Y_su) * p.f_bu_su * rho_5 + (1.0 - p.Y_aa) * p.f_bu_aa * rho_6 - rho_9
    dy[5] = (
        D * (influent[5] - S_pro)
        + (1.0 - p.Y_su) * p.f_pro_su * rho_5
        + (1.0 - p.Y_aa) * p.f_pro_aa * rho_6
        + (1.0 - p.Y_c4) * 0.54 * rho_8
        - rho_10
    )
    dy[6] = (
        D * (influent[6] - S_ac)
        + (1.0 - p.Y_su) * p.f_ac_su * rho_5
        + (1.0 - p.Y_aa) * p.f_ac_aa * rho_6
        + (1.0 - p.Y_fa) * 0.7 * rho_7
        + (1.0 - p.Y_c4) * 0.31 * rho_8
        + (1.0 - p.Y_c4) * 0.8 * rho_9
        + (1.0 - p.Y_pro) * 0.57 * rho_10
        - rho_11
    )
    dy[7] = (
        D * (influent[7] - S_h2)
        + (1.0 - p.Y_su) * p.f_h2_su * rho_5
        + (1.0 - p.Y_aa) * p.f_h2_aa * rho_6
        + (1.0 - p.Y_fa) * 0.3 * rho_7
        + (1.0 - p.Y_c4) * 0.15 * rho_8
        + (1.0 - p.Y_c4) * 0.2 * rho_9
        + (1.0 - p.Y_pro) * 0.43 * rho_10
        - rho_12
        - rho_T_8
    )
    dy[8] = D * (influent[8] - S_ch4) + (1.0 - p.Y_ac) * rho_11 + (1.0 - p.Y_h2) * rho_12 - rho_T_9

    decay_sum = rho_13 + rho_14 + rho_15 + rho_16 + rho_17 + rho_18 + rho_19
    dy[9] = (
        D * (influent[9] - S_IC)
        - (
            s_1 * rho_1
            + s_2 * rho_2
            + s_3 * rho_3
            + s_4 * rho_4
            + s_5 * rho_5
            + s_6 * rho_6
            + s_7 * rho_7
            + s_8 * rho_8
            + s_9 * rho_9
            + s_10 * rho_10
            + s_11 * rho_11
            + s_12 * rho_12
            + s_13 * decay_sum
        )
        - rho_T_10
    )
    dy[10] = (
        D * (influent[10] - S_IN)
        - p.Y_su * p.N_bac * rho_5
        + (p.N_aa - p.Y_aa * p.N_bac) * rho_6
        - p.Y_fa * p.N_bac * rho_7
        - p.Y_c4 * p.N_bac * rho_8
        - p.Y_c4 * p.N_bac * rho_9
        - p.Y_pro * p.N_bac * rho_10
        - p.Y_ac * p.N_bac * rho_11
        - p.Y_h2 * p.N_bac * rho_12
        + (p.N_bac - p.N_xc) * decay_sum
        + (p.N_xc - p.f_xI_xc * p.N_I - p.f_sI_xc * p.N_I - p.f_pr_xc * p.N_aa) * rho_1
    )
    dy[11] = D * (influent[11] - S_I) + p.f_sI_xc * rho_1

    # Particulate states (12..23)
    dy[12] = D * (influent[12] - X_xc) - rho_1 + decay_sum
    dy[13] = D * (influent[13] - X_ch) + p.f_ch_xc * rho_1 - rho_2
    dy[14] = D * (influent[14] - X_pr) + p.f_pr_xc * rho_1 - rho_3
    dy[15] = D * (influent[15] - X_li) + p.f_li_xc * rho_1 - rho_4
    dy[16] = D * (influent[16] - X_su) + p.Y_su * rho_5 - rho_13
    dy[17] = D * (influent[17] - X_aa) + p.Y_aa * rho_6 - rho_14
    dy[18] = D * (influent[18] - X_fa) + p.Y_fa * rho_7 - rho_15
    dy[19] = D * (influent[19] - X_c4) + p.Y_c4 * rho_8 + p.Y_c4 * rho_9 - rho_16
    dy[20] = D * (influent[20] - X_pro) + p.Y_pro * rho_10 - rho_17
    dy[21] = D * (influent[21] - X_ac) + p.Y_ac * rho_11 - rho_18
    dy[22] = D * (influent[22] - X_h2) + p.Y_h2 * rho_12 - rho_19
    dy[23] = D * (influent[23] - X_I) + p.f_xI_xc * rho_1

    # Strong ions (24..25)
    dy[24] = D * (influent[24] - S_cat)
    dy[25] = D * (influent[25] - S_an)

    # Acid-base dissociated states (26..31)
    dy[26] = -rho_A_4
    dy[27] = -rho_A_5
    dy[28] = -rho_A_6
    dy[29] = -rho_A_7
    dy[30] = -rho_A_10
    dy[31] = -rho_A_11

    # Gas phase states (32..34)
    V_ratio = p.V_liq / p.V_gas
    dy[32] = -S_gas_h2 * q_gas / p.V_gas + rho_T_8 * V_ratio
    dy[33] = -S_gas_ch4 * q_gas / p.V_gas + rho_T_9 * V_ratio
    dy[34] = -S_gas_co2 * q_gas / p.V_gas + rho_T_10 * V_ratio

    return dy


def compute_cod_balance(
    y: np.ndarray,
    dy: np.ndarray,
    q_in: float,
    influent: np.ndarray,
    p: ADM1Params = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute instantaneous COD mass-balance residual across liquid + gas phases [kg COD/d].

    Exact conservation requires:
        V_liq * d(COD_liq)/dt + V_gas * d(COD_gas)/dt = q_in * (COD_in - COD_liq) - q_gas * COD_gas
    """
    cod_in = float(np.sum(influent[list(COD_LIQUID_INDICES)]))
    cod_liq = float(np.sum(y[list(COD_LIQUID_INDICES)]))
    cod_gas = float(y[32] + y[33])

    obs = compute_observables(y, p)
    q_gas_head = obs["q_gas_head"]

    d_cod_accum = p.V_liq * float(np.sum(dy[list(COD_LIQUID_INDICES)])) + p.V_gas * float(dy[32] + dy[33])
    cod_in_flux = q_in * cod_in
    cod_out_flux = q_in * cod_liq + q_gas_head * cod_gas
    residual = d_cod_accum - (cod_in_flux - cod_out_flux)
    rel_error = abs(residual) / max(cod_in_flux, 1.0e-12)
    return {
        "cod_in_flux_kg_d": cod_in_flux,
        "cod_out_flux_kg_d": cod_out_flux,
        "cod_accum_kg_d": d_cod_accum,
        "cod_residual_kg_d": residual,
        "cod_relative_error": rel_error,
    }
