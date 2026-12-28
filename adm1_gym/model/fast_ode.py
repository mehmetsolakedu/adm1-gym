"""Numba-accelerated BSM2-ADM1 35-ODE RHS and L-stable SDIRK4(3) stiff integrator.

Implements Hairer & Wanner (1996, Solving ODEs II, Section IV.6, p. 100) 5-stage,
4th-order L-stable stiffly accurate SDIRK4(3) with embedded 3rd-order adaptive
step-size control, simplified Newton iterations, Jacobian reuse, and explicit
numerical failure reporting (zero silent masking).
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def adm1_rhs_numba(
    y: np.ndarray,
    q_in: float,
    influent: np.ndarray,
    p: np.ndarray,
    dy: np.ndarray,
) -> None:
    """In-place Rosen & Jeppsson (2006) BSM2-ADM1 35-ODE right-hand side."""
    # Unpack parameters
    V_liq = p[0]
    V_gas = p[1]
    T_op = p[2]
    P_atm = p[3]
    R = p[4]

    f_sI_xc = p[5]
    f_xI_xc = p[6]
    f_ch_xc = p[7]
    f_pr_xc = p[8]
    f_li_xc = p[9]
    f_fa_li = p[10]

    f_h2_su = p[11]
    f_bu_su = p[12]
    f_pro_su = p[13]
    f_ac_su = p[14]

    f_h2_aa = p[15]
    f_va_aa = p[16]
    f_bu_aa = p[17]
    f_pro_aa = p[18]
    f_ac_aa = p[19]

    N_xc = p[20]
    N_I = p[21]
    N_aa = p[22]
    N_bac = p[23]

    C_xc = p[24]
    C_sI = p[25]
    C_ch = p[26]
    C_pr = p[27]
    C_li = p[28]
    C_xI = p[29]
    C_su = p[30]
    C_aa = p[31]
    C_fa = p[32]
    C_va = p[33]
    C_bu = p[34]
    C_pro = p[35]
    C_ac = p[36]
    C_ch4 = p[37]
    C_bac = p[38]

    Y_su = p[39]
    Y_aa = p[40]
    Y_fa = p[41]
    Y_c4 = p[42]
    Y_pro = p[43]
    Y_ac = p[44]
    Y_h2 = p[45]

    k_dis = p[46]
    k_hyd_ch = p[47]
    k_hyd_pr = p[48]
    k_hyd_li = p[49]
    K_S_IN = p[50]

    k_m_su = p[51]
    K_S_su = p[52]
    pH_UL_aa = p[53]
    pH_LL_aa = p[54]
    k_m_aa = p[55]
    K_S_aa = p[56]
    k_m_fa = p[57]
    K_S_fa = p[58]
    K_I_h2_fa = p[59]
    k_m_c4 = p[60]
    K_S_c4 = p[61]
    K_I_h2_c4 = p[62]
    k_m_pro = p[63]
    K_S_pro = p[64]
    K_I_h2_pro = p[65]
    k_m_ac = p[66]
    K_S_ac = p[67]
    K_I_nh3 = p[68]
    pH_UL_ac = p[69]
    pH_LL_ac = p[70]
    k_m_h2 = p[71]
    K_S_h2 = p[72]
    pH_UL_h2 = p[73]
    pH_LL_h2 = p[74]

    k_dec_Xsu = p[75]
    k_dec_Xaa = p[76]
    k_dec_Xfa = p[77]
    k_dec_Xc4 = p[78]
    k_dec_Xpro = p[79]
    k_dec_Xac = p[80]
    k_dec_Xh2 = p[81]

    k_AB_va = p[82]
    k_AB_bu = p[83]
    k_AB_pro = p[84]
    k_AB_ac = p[85]
    k_AB_co2 = p[86]
    k_AB_IN = p[87]

    k_p = p[88]
    k_La = p[89]
    K_w = p[90]
    K_a_va = p[91]
    K_a_bu = p[92]
    K_a_pro = p[93]
    K_a_ac = p[94]
    K_a_co2 = p[95]
    K_a_IN = p[96]
    p_gas_h2o = p[97]
    K_H_co2 = p[98]
    K_H_ch4 = p[99]
    K_H_h2 = p[100]

    # Unpack states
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

    # Charge balance for S_H+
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
    S_H = -0.5 * phi + 0.5 * math.sqrt(phi * phi + 4.0 * K_w)

    # Hill-type pH inhibition (Rosen & Jeppsson 2006)
    K_pH_aa = 10.0 ** (-0.5 * (pH_LL_aa + pH_UL_aa))
    n_aa = 3.0 / (pH_UL_aa - pH_LL_aa)
    K_pH_aa_n = K_pH_aa ** n_aa
    I_pH_aa = K_pH_aa_n / (S_H ** n_aa + K_pH_aa_n)

    K_pH_ac = 10.0 ** (-0.5 * (pH_LL_ac + pH_UL_ac))
    n_ac = 3.0 / (pH_UL_ac - pH_LL_ac)
    K_pH_ac_n = K_pH_ac ** n_ac
    I_pH_ac = K_pH_ac_n / (S_H ** n_ac + K_pH_ac_n)

    K_pH_h2 = 10.0 ** (-0.5 * (pH_LL_h2 + pH_UL_h2))
    n_h2 = 3.0 / (pH_UL_h2 - pH_LL_h2)
    K_pH_h2_n = K_pH_h2 ** n_h2
    I_pH_h2 = K_pH_h2_n / (S_H ** n_h2 + K_pH_h2_n)

    S_IN_pos = S_IN if S_IN > 1.0e-12 else 1.0e-12
    S_h2_pos = S_h2 if S_h2 > 0.0 else 0.0
    S_nh3_pos = S_nh3 if S_nh3 > 0.0 else 0.0

    I_IN_lim = 1.0 / (1.0 + K_S_IN / S_IN_pos)
    I_h2_fa = 1.0 / (1.0 + S_h2_pos / K_I_h2_fa)
    I_h2_c4 = 1.0 / (1.0 + S_h2_pos / K_I_h2_c4)
    I_h2_pro = 1.0 / (1.0 + S_h2_pos / K_I_h2_pro)
    I_nh3 = 1.0 / (1.0 + S_nh3_pos / K_I_nh3)

    I_5 = I_pH_aa * I_IN_lim
    I_6 = I_5
    I_7 = I_5 * I_h2_fa
    I_8 = I_5 * I_h2_c4
    I_9 = I_8
    I_10 = I_5 * I_h2_pro
    I_11 = I_pH_ac * I_IN_lim * I_nh3
    I_12 = I_pH_h2 * I_IN_lim

    # Biochemical process rates rho_1..rho_19
    rho_1 = k_dis * X_xc
    rho_2 = k_hyd_ch * X_ch
    rho_3 = k_hyd_pr * X_pr
    rho_4 = k_hyd_li * X_li

    rho_5 = k_m_su * (S_su / (K_S_su + S_su)) * X_su * I_5
    rho_6 = k_m_aa * (S_aa / (K_S_aa + S_aa)) * X_aa * I_6
    rho_7 = k_m_fa * (S_fa / (K_S_fa + S_fa)) * X_fa * I_7
    S_c4_sum = S_va + S_bu + 1.0e-12
    rho_8 = k_m_c4 * (S_va / (K_S_c4 + S_va)) * X_c4 * (S_va / S_c4_sum) * I_8
    rho_9 = k_m_c4 * (S_bu / (K_S_c4 + S_bu)) * X_c4 * (S_bu / S_c4_sum) * I_9
    rho_10 = k_m_pro * (S_pro / (K_S_pro + S_pro)) * X_pro * I_10
    rho_11 = k_m_ac * (S_ac / (K_S_ac + S_ac)) * X_ac * I_11
    rho_12 = k_m_h2 * (S_h2 / (K_S_h2 + S_h2)) * X_h2 * I_12

    rho_13 = k_dec_Xsu * X_su
    rho_14 = k_dec_Xaa * X_aa
    rho_15 = k_dec_Xfa * X_fa
    rho_16 = k_dec_Xc4 * X_c4
    rho_17 = k_dec_Xpro * X_pro
    rho_18 = k_dec_Xac * X_ac
    rho_19 = k_dec_Xh2 * X_h2

    # Acid-base rates
    rho_A_4 = k_AB_va * (S_va_ion * (K_a_va + S_H) - K_a_va * S_va)
    rho_A_5 = k_AB_bu * (S_bu_ion * (K_a_bu + S_H) - K_a_bu * S_bu)
    rho_A_6 = k_AB_pro * (S_pro_ion * (K_a_pro + S_H) - K_a_pro * S_pro)
    rho_A_7 = k_AB_ac * (S_ac_ion * (K_a_ac + S_H) - K_a_ac * S_ac)
    rho_A_10 = k_AB_co2 * (S_hco3_ion * (K_a_co2 + S_H) - K_a_co2 * S_IC)
    rho_A_11 = k_AB_IN * (S_nh3 * (K_a_IN + S_H) - K_a_IN * S_IN)

    # Gas phase
    RT = R * T_op
    p_gas_h2 = S_gas_h2 * RT / 16.0
    p_gas_ch4 = S_gas_ch4 * RT / 64.0
    p_gas_co2 = S_gas_co2 * RT
    P_gas = p_gas_h2 + p_gas_ch4 + p_gas_co2 + p_gas_h2o
    q_gas_raw = k_p * (P_gas - P_atm)
    q_gas = q_gas_raw if q_gas_raw > 0.0 else 0.0

    S_co2 = S_IC - S_hco3_ion
    rho_T_8 = k_La * (S_h2 - 16.0 * K_H_h2 * p_gas_h2)
    rho_T_9 = k_La * (S_ch4 - 64.0 * K_H_ch4 * p_gas_ch4)
    rho_T_10 = k_La * (S_co2 - K_H_co2 * p_gas_co2)

    # Carbon balance stoichiometric terms
    s_1 = -C_xc + f_sI_xc * C_sI + f_ch_xc * C_ch + f_pr_xc * C_pr + f_li_xc * C_li + f_xI_xc * C_xI
    s_2 = -C_ch + C_su
    s_3 = -C_pr + C_aa
    s_4 = -C_li + (1.0 - f_fa_li) * C_su + f_fa_li * C_fa
    s_5 = -C_su + (1.0 - Y_su) * (f_bu_su * C_bu + f_pro_su * C_pro + f_ac_su * C_ac) + Y_su * C_bac
    s_6 = -C_aa + (1.0 - Y_aa) * (f_va_aa * C_va + f_bu_aa * C_bu + f_pro_aa * C_pro + f_ac_aa * C_ac) + Y_aa * C_bac
    s_7 = -C_fa + (1.0 - Y_fa) * 0.7 * C_ac + Y_fa * C_bac
    s_8 = -C_va + (1.0 - Y_c4) * 0.54 * C_pro + (1.0 - Y_c4) * 0.31 * C_ac + Y_c4 * C_bac
    s_9 = -C_bu + (1.0 - Y_c4) * 0.8 * C_ac + Y_c4 * C_bac
    s_10 = -C_pro + (1.0 - Y_pro) * 0.57 * C_ac + Y_pro * C_bac
    s_11 = -C_ac + (1.0 - Y_ac) * C_ch4 + Y_ac * C_bac
    s_12 = (1.0 - Y_h2) * C_ch4 + Y_h2 * C_bac
    s_13 = -C_bac + C_xc

    D = q_in / V_liq

    dy[0] = D * (influent[0] - S_su) + rho_2 + (1.0 - f_fa_li) * rho_4 - rho_5
    dy[1] = D * (influent[1] - S_aa) + rho_3 - rho_6
    dy[2] = D * (influent[2] - S_fa) + f_fa_li * rho_4 - rho_7
    dy[3] = D * (influent[3] - S_va) + (1.0 - Y_aa) * f_va_aa * rho_6 - rho_8
    dy[4] = D * (influent[4] - S_bu) + (1.0 - Y_su) * f_bu_su * rho_5 + (1.0 - Y_aa) * f_bu_aa * rho_6 - rho_9
    dy[5] = (
        D * (influent[5] - S_pro)
        + (1.0 - Y_su) * f_pro_su * rho_5
        + (1.0 - Y_aa) * f_pro_aa * rho_6
        + (1.0 - Y_c4) * 0.54 * rho_8
        - rho_10
    )
    dy[6] = (
        D * (influent[6] - S_ac)
        + (1.0 - Y_su) * f_ac_su * rho_5
        + (1.0 - Y_aa) * f_ac_aa * rho_6
        + (1.0 - Y_fa) * 0.7 * rho_7
        + (1.0 - Y_c4) * 0.31 * rho_8
        + (1.0 - Y_c4) * 0.8 * rho_9
        + (1.0 - Y_pro) * 0.57 * rho_10
        - rho_11
    )
    dy[7] = (
        D * (influent[7] - S_h2)
        + (1.0 - Y_su) * f_h2_su * rho_5
        + (1.0 - Y_aa) * f_h2_aa * rho_6
        + (1.0 - Y_fa) * 0.3 * rho_7
        + (1.0 - Y_c4) * 0.15 * rho_8
        + (1.0 - Y_c4) * 0.2 * rho_9
        + (1.0 - Y_pro) * 0.43 * rho_10
        - rho_12
        - rho_T_8
    )
    dy[8] = D * (influent[8] - S_ch4) + (1.0 - Y_ac) * rho_11 + (1.0 - Y_h2) * rho_12 - rho_T_9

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
        - Y_su * N_bac * rho_5
        + (N_aa - Y_aa * N_bac) * rho_6
        - Y_fa * N_bac * rho_7
        - Y_c4 * N_bac * rho_8
        - Y_c4 * N_bac * rho_9
        - Y_pro * N_bac * rho_10
        - Y_ac * N_bac * rho_11
        - Y_h2 * N_bac * rho_12
        + (N_bac - N_xc) * decay_sum
        + (N_xc - f_xI_xc * N_I - f_sI_xc * N_I - f_pr_xc * N_aa) * rho_1
    )
    dy[11] = D * (influent[11] - S_I) + f_sI_xc * rho_1

    dy[12] = D * (influent[12] - X_xc) - rho_1 + decay_sum
    dy[13] = D * (influent[13] - X_ch) + f_ch_xc * rho_1 - rho_2
    dy[14] = D * (influent[14] - X_pr) + f_pr_xc * rho_1 - rho_3
    dy[15] = D * (influent[15] - X_li) + f_li_xc * rho_1 - rho_4
    dy[16] = D * (influent[16] - X_su) + Y_su * rho_5 - rho_13
    dy[17] = D * (influent[17] - X_aa) + Y_aa * rho_6 - rho_14
    dy[18] = D * (influent[18] - X_fa) + Y_fa * rho_7 - rho_15
    dy[19] = D * (influent[19] - X_c4) + Y_c4 * rho_8 + Y_c4 * rho_9 - rho_16
    dy[20] = D * (influent[20] - X_pro) + Y_pro * rho_10 - rho_17
    dy[21] = D * (influent[21] - X_ac) + Y_ac * rho_11 - rho_18
    dy[22] = D * (influent[22] - X_h2) + Y_h2 * rho_12 - rho_19
    dy[23] = D * (influent[23] - X_I) + f_xI_xc * rho_1

    dy[24] = D * (influent[24] - S_cat)
    dy[25] = D * (influent[25] - S_an)

    dy[26] = -rho_A_4
    dy[27] = -rho_A_5
    dy[28] = -rho_A_6
    dy[29] = -rho_A_7
    dy[30] = -rho_A_10
    dy[31] = -rho_A_11

    V_ratio = V_liq / V_gas
    dy[32] = -S_gas_h2 * q_gas / V_gas + rho_T_8 * V_ratio
    dy[33] = -S_gas_ch4 * q_gas / V_gas + rho_T_9 * V_ratio
    dy[34] = -S_gas_co2 * q_gas / V_gas + rho_T_10 * V_ratio


@njit(cache=True, fastmath=False)
def _lu_factor(A: np.ndarray, piv: np.ndarray) -> bool:
    """In-place LU factorization with partial pivoting. Returns False if singular."""
    n = A.shape[0]
    for i in range(n):
        piv[i] = i
    for k in range(n):
        max_val = abs(A[k, k])
        max_row = k
        for i in range(k + 1, n):
            v = abs(A[i, k])
            if v > max_val:
                max_val = v
                max_row = i
        if max_val < 1.0e-30 or math.isnan(max_val):
            return False
        if max_row != k:
            tmp_p = piv[k]
            piv[k] = piv[max_row]
            piv[max_row] = tmp_p
            for j in range(n):
                tmp = A[k, j]
                A[k, j] = A[max_row, j]
                A[max_row, j] = tmp
        akk = A[k, k]
        for i in range(k + 1, n):
            lik = A[i, k] / akk
            A[i, k] = lik
            for j in range(k + 1, n):
                A[i, j] -= lik * A[k, j]
    return True


@njit(cache=True, fastmath=False)
def _lu_solve(LU: np.ndarray, piv: np.ndarray, b: np.ndarray, x: np.ndarray) -> None:
    """Solve LU x = P b using factors from _lu_factor."""
    n = LU.shape[0]
    for i in range(n):
        x[i] = b[piv[i]]
    for i in range(n):
        s = x[i]
        for j in range(i):
            s -= LU[i, j] * x[j]
        x[i] = s
    for i in range(n - 1, -1, -1):
        s = x[i]
        for j in range(i + 1, n):
            s -= LU[i, j] * x[j]
        x[i] = s / LU[i, i]


@njit(cache=True, fastmath=False)
def _compute_jacobian(
    y: np.ndarray,
    f0: np.ndarray,
    q_in: float,
    influent: np.ndarray,
    p: np.ndarray,
    J: np.ndarray,
    y_pert: np.ndarray,
    f_pert: np.ndarray,
) -> int:
    """Forward finite-difference Jacobian of ADM1 RHS (35 calls)."""
    n = 35
    eps_sqrt = 1.4901161193847656e-8
    for i in range(n):
        y_pert[i] = y[i]
    for j in range(n):
        yj = y[j]
        step = eps_sqrt * max(abs(yj), 1.0e-7)
        y_pert[j] = yj + step
        adm1_rhs_numba(y_pert, q_in, influent, p, f_pert)
        inv_step = 1.0 / (y_pert[j] - yj)
        for i in range(n):
            J[i, j] = (f_pert[i] - f0[i]) * inv_step
        y_pert[j] = yj
    return n


@njit(cache=True, fastmath=False)
def integrate_sdirk4_vec(
    y0: np.ndarray,
    t_span: float,
    q_in: float,
    influent: np.ndarray,
    p: np.ndarray,
    rtol: float,
    atol_vec: np.ndarray,
    max_steps: int = 2000,
    h_init: float = 0.0,
) -> tuple[np.ndarray, int, int, int]:
    """Integrate 35-state BSM2-ADM1 from t=0 to t=t_span using Hairer-Wanner SDIRK4(3)
    with per-component absolute tolerances ``atol_vec`` (shape ``(35,)``).

    Returns:
        (y_out, status, nfev, nsteps)
        status == 0: success
        status == -1: NaN/Inf detected
        status == -2: step size underflow (h < h_min)
        status == -3: exceeded max_steps
        status == -4: singular iteration matrix
    """
    n = 35
    y = y0.copy()
    if math.isnan(t_span) or math.isinf(t_span) or t_span < 0.0:
        return y, -1, 0, 0
    if t_span == 0.0:
        return y, 0, 0, 0

    # Hairer & Wanner (1996) Vol II, p. 100 exact rational 5-stage L-stable SDIRK4(3)
    gamma = 0.25
    a21 = 0.5
    a31 = 17.0 / 50.0
    a32 = -1.0 / 25.0
    a41 = 371.0 / 1360.0
    a42 = -137.0 / 2720.0
    a43 = 15.0 / 544.0
    a51 = 25.0 / 24.0
    a52 = -49.0 / 48.0
    a53 = 125.0 / 16.0
    a54 = -85.0 / 12.0

    # Embedded error weights e_i = b_i - bhat_i (b_i = a5i, b_5 = gamma = 1/4)
    # bhat = [59/48, -17/96, 225/32, -85/12, 0]
    e1 = 25.0 / 24.0 - 59.0 / 48.0    # -3/16
    e2 = -49.0 / 48.0 + 17.0 / 96.0   # -27/32
    e3 = 125.0 / 16.0 - 225.0 / 32.0  # 25/32
    e4 = 0.0                           # -85/12 - (-85/12) = 0
    e5 = 0.25                          # 1/4

    # Work buffers
    f0 = np.empty(n, dtype=np.float64)
    y_pert = np.empty(n, dtype=np.float64)
    f_pert = np.empty(n, dtype=np.float64)
    J = np.empty((n, n), dtype=np.float64)
    W = np.empty((n, n), dtype=np.float64)
    piv = np.empty(n, dtype=np.int64)

    K = np.empty((5, n), dtype=np.float64)
    y_stage = np.empty(n, dtype=np.float64)
    z = np.empty(n, dtype=np.float64)
    rhs_n = np.empty(n, dtype=np.float64)
    dz = np.empty(n, dtype=np.float64)
    f_s = np.empty(n, dtype=np.float64)
    y_new = np.empty(n, dtype=np.float64)
    base = np.empty(n, dtype=np.float64)
    err_raw = np.empty(n, dtype=np.float64)
    err_filt = np.empty(n, dtype=np.float64)

    t = 0.0
    nfev = 0
    nsteps = 0

    # Initial step size heuristic
    adm1_rhs_numba(y, q_in, influent, p, f0)
    nfev += 1
    for i in range(n):
        if math.isnan(f0[i]) or math.isinf(f0[i]):
            return y, -1, nfev, nsteps

    if h_init > 0.0:
        h = min(h_init, t_span)
    else:
        h = min(0.05, t_span * 0.25)

    h_min = 1.0e-11
    h_max = min(t_span, 2.0)

    jac_fresh = False
    jac_reused = False
    lu_fresh = False
    h_lu = -1.0
    newton_tol = max(1.0e-2, min(0.1, rtol ** 0.25)) * 0.1
    max_newton = 7
    neg_floor = np.empty(n, dtype=np.float64)
    for i in range(n):
        nf = 100.0 * atol_vec[i]
        neg_floor[i] = -nf if nf > 1.0e-6 else -1.0e-6

    while t < t_span - 1.0e-13:
        if nsteps >= max_steps:
            return y, -3, nfev, nsteps
        if h < h_min:
            return y, -2, nfev, nsteps
        if t + h > t_span:
            h = t_span - t

        if not jac_fresh:
            adm1_rhs_numba(y, q_in, influent, p, f0)
            nfev += 1
            nfev += _compute_jacobian(y, f0, q_in, influent, p, J, y_pert, f_pert)
            jac_fresh = True
            jac_reused = False
            lu_fresh = False

        if (not lu_fresh) or abs(h - h_lu) / max(h_lu, 1.0e-15) > 0.2:
            gh = gamma * h
            for i in range(n):
                for j in range(n):
                    W[i, j] = -gh * J[i, j]
                W[i, i] += 1.0
            if not _lu_factor(W, piv):
                h *= 0.25
                jac_fresh = False
                lu_fresh = False
                if h < h_min:
                    return y, -4, nfev, nsteps
                continue
            lu_fresh = True
            h_lu = h

        # Solve 5 SDIRK stages
        stage_ok = True
        slow_newton = False
        gh = gamma * h

        for s in range(5):
            # Base vector: y + h * sum_{j<s} a_{sj} K[j]
            if s == 0:
                for i in range(n):
                    base[i] = y[i]
                    z[i] = gh * f0[i]
            elif s == 1:
                for i in range(n):
                    base[i] = y[i] + h * a21 * K[0, i]
                    z[i] = gh * K[0, i]
            elif s == 2:
                for i in range(n):
                    base[i] = y[i] + h * (a31 * K[0, i] + a32 * K[1, i])
                    z[i] = gh * K[1, i]
            elif s == 3:
                for i in range(n):
                    base[i] = y[i] + h * (a41 * K[0, i] + a42 * K[1, i] + a43 * K[2, i])
                    z[i] = gh * K[2, i]
            else:
                for i in range(n):
                    base[i] = y[i] + h * (
                        a51 * K[0, i] + a52 * K[1, i] + a53 * K[2, i] + a54 * K[3, i]
                    )
                    z[i] = gh * K[3, i]

            converged = False
            prev_norm = 1.0e30
            for it in range(max_newton):
                for i in range(n):
                    y_stage[i] = base[i] + z[i]
                adm1_rhs_numba(y_stage, q_in, influent, p, f_s)
                nfev += 1

                nonfinite = False
                for i in range(n):
                    if math.isnan(f_s[i]) or math.isinf(f_s[i]):
                        nonfinite = True
                        break
                    rhs_n[i] = gh * f_s[i] - z[i]
                if nonfinite:
                    stage_ok = False
                    break

                _lu_solve(W, piv, rhs_n, dz)

                # Scaled norm of Newton update
                sq = 0.0
                for i in range(n):
                    z[i] += dz[i]
                    sc = atol_vec[i] + rtol * max(abs(y[i]), abs(base[i] + z[i]))
                    r = dz[i] / sc
                    sq += r * r
                norm = math.sqrt(sq / n)
                if math.isnan(norm) or math.isinf(norm):
                    stage_ok = False
                    break
                if it > 0 and norm > 1.5 * prev_norm and norm > 1.0:
                    stage_ok = False
                    break
                if norm < newton_tol:
                    converged = True
                    if it >= 4:
                        slow_newton = True
                    break
                prev_norm = norm

            if (not stage_ok) or (not converged):
                stage_ok = False
                break

            inv_gh = 1.0 / gh
            for i in range(n):
                K[s, i] = z[i] * inv_gh

        if not stage_ok:
            if jac_reused:
                # Recompute stale Jacobian at current y before halving step
                jac_fresh = False
                jac_reused = False
                lu_fresh = False
            else:
                h *= 0.5
                lu_fresh = False
            continue

        # Stiffly accurate update: y_new = y_stage from final stage (s=4)
        # Apply Hairer & Wanner (1996, Vol II, Sec IV.8) Shampine-filtered error estimator:
        # err_filt = (I - gamma*h*J)^{-1} * (h * sum(e_i K_i)) to damp stiff amplification.
        bad_state = False
        for i in range(n):
            val = base[i] + z[i]
            y_new[i] = val
            if math.isnan(val) or math.isinf(val) or val < neg_floor[i]:
                bad_state = True
                break
            err_raw[i] = h * (e1 * K[0, i] + e2 * K[1, i] + e3 * K[2, i] + e4 * K[3, i] + e5 * K[4, i])

        if bad_state:
            h *= 0.25
            jac_fresh = False
            jac_reused = False
            lu_fresh = False
            continue

        _lu_solve(W, piv, err_raw, err_filt)
        err_sq = 0.0
        for i in range(n):
            sc = atol_vec[i] + rtol * max(abs(y[i]), abs(y_new[i]))
            r = err_filt[i] / sc
            err_sq += r * r

        err = math.sqrt(err_sq / n)
        if err <= 1.0:
            # Accept step
            t += h
            nsteps += 1
            for i in range(n):
                y[i] = y_new[i]
            # Keep Jacobian if Newton converged quickly, else refresh
            if slow_newton:
                jac_fresh = False
                jac_reused = False
                lu_fresh = False
            else:
                adm1_rhs_numba(y, q_in, influent, p, f0)
                nfev += 1
                jac_reused = True
                if nsteps % 4 == 0:
                    jac_fresh = False
                    jac_reused = False

            # PI-like safe step size growth
            fac = 0.9 * (max(err, 1.0e-6) ** (-0.25))
            if fac > 3.0:
                fac = 3.0
            elif fac < 0.2:
                fac = 0.2
            h = min(h_max, h * fac)
        else:
            # Reject step
            fac = 0.9 * (err ** (-0.25))
            if fac < 0.15:
                fac = 0.15
            elif fac > 0.7:
                fac = 0.7
            h *= fac
            lu_fresh = False

    return y, 0, nfev, nsteps


@njit(cache=True, fastmath=False)
def integrate_sdirk4(
    y0: np.ndarray,
    t_span: float,
    q_in: float,
    influent: np.ndarray,
    p: np.ndarray,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    max_steps: int = 2000,
    h_init: float = 0.0,
) -> tuple[np.ndarray, int, int, int]:
    """Scalar-``atol`` wrapper around :func:`integrate_sdirk4_vec` (backward-compatible API)."""
    atol_vec = np.empty(35, dtype=np.float64)
    for i in range(35):
        atol_vec[i] = atol
    return integrate_sdirk4_vec(y0, t_span, q_in, influent, p, rtol, atol_vec, max_steps, h_init)
