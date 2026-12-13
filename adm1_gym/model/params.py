"""BSM2-ADM1 parameters, influent defaults, and reference steady states.

Based on Rosen & Jeppsson (2006), "Aspects on ADM1 Implementation within the BSM2 Framework",
Lund University Technical Report LUTEDX/(TEIE-7224)/1-35/(2006), and
Rosen et al. (2006), Water Science & Technology 54(4), 11-19.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Canonical 35-state ordering (BSM2-ADM1 ODE formulation)
STATE_NAMES: tuple[str, ...] = (
    # Soluble states (0..11) [kg COD/m3, except S_IC (kmol C/m3) and S_IN (kmol N/m3)]
    "S_su",
    "S_aa",
    "S_fa",
    "S_va",
    "S_bu",
    "S_pro",
    "S_ac",
    "S_h2",
    "S_ch4",
    "S_IC",
    "S_IN",
    "S_I",
    # Particulate states (12..23) [kg COD/m3]
    "X_xc",
    "X_ch",
    "X_pr",
    "X_li",
    "X_su",
    "X_aa",
    "X_fa",
    "X_c4",
    "X_pro",
    "X_ac",
    "X_h2",
    "X_I",
    # Strong ions (24..25) [kmol/m3]
    "S_cat",
    "S_an",
    # Acid-base dissociated states (26..31) [kg COD/m3 for VFAs, kmol/m3 for HCO3-, NH3]
    "S_va_ion",
    "S_bu_ion",
    "S_pro_ion",
    "S_ac_ion",
    "S_hco3_ion",
    "S_nh3",
    # Gas-phase states (32..34) [kg COD/m3 for H2, CH4; kmol C/m3 for CO2]
    "S_gas_h2",
    "S_gas_ch4",
    "S_gas_co2",
)

STATE_IDX: dict[str, int] = {name: i for i, name in enumerate(STATE_NAMES)}
N_STATES: int = len(STATE_NAMES)  # 35

# Influent vector indices correspond to states 0..25 (26 liquid influent concentrations)
N_INFLUENT: int = 26


@dataclass(frozen=True)
class ADM1Params:
    """Complete BSM2-ADM1 parameter set (Rosen & Jeppsson, 2006) at 35 degC."""

    # Reactor geometry & operating conditions
    V_liq: float = 3400.0       # m3
    V_gas: float = 300.0        # m3
    T_base: float = 298.15      # K
    T_op: float = 308.15        # K (35 degC mesophilic)
    P_atm: float = 1.013        # bar
    R: float = 0.083145         # bar * M^-1 * K^-1

    # Stoichiometric fractions
    f_sI_xc: float = 0.1
    f_xI_xc: float = 0.2
    f_ch_xc: float = 0.2
    f_pr_xc: float = 0.2
    f_li_xc: float = 0.3

    f_fa_li: float = 0.95

    f_h2_su: float = 0.19
    f_bu_su: float = 0.13
    f_pro_su: float = 0.27
    f_ac_su: float = 0.41

    f_h2_aa: float = 0.06
    f_va_aa: float = 0.23
    f_bu_aa: float = 0.26
    f_pro_aa: float = 0.05
    f_ac_aa: float = 0.40

    # Nitrogen contents [kmol N / kg COD]
    N_xc: float = 0.0376 / 14.0
    N_I: float = 0.06 / 14.0
    N_aa: float = 0.007
    N_bac: float = 0.08 / 14.0

    # Carbon contents [kmol C / kg COD]
    C_xc: float = 0.02786
    C_sI: float = 0.03
    C_ch: float = 0.0313
    C_pr: float = 0.03
    C_li: float = 0.022
    C_xI: float = 0.03
    C_su: float = 0.0313
    C_aa: float = 0.03
    C_fa: float = 0.0217
    C_va: float = 0.024
    C_bu: float = 0.025
    C_pro: float = 0.0268
    C_ac: float = 0.0313
    C_ch4: float = 0.0156
    C_bac: float = 0.0313

    # Biomass yields [kg COD_X / kg COD_S]
    Y_su: float = 0.10
    Y_aa: float = 0.08
    Y_fa: float = 0.06
    Y_c4: float = 0.06
    Y_pro: float = 0.04
    Y_ac: float = 0.05
    Y_h2: float = 0.06

    # Biochemical kinetic parameters
    k_dis: float = 0.5          # d^-1
    k_hyd_ch: float = 10.0      # d^-1
    k_hyd_pr: float = 10.0      # d^-1
    k_hyd_li: float = 10.0      # d^-1
    K_S_IN: float = 1.0e-4      # M

    k_m_su: float = 30.0        # d^-1
    K_S_su: float = 0.5         # kg COD/m3
    pH_UL_aa: float = 5.5
    pH_LL_aa: float = 4.0

    k_m_aa: float = 50.0        # d^-1
    K_S_aa: float = 0.3         # kg COD/m3

    k_m_fa: float = 6.0         # d^-1
    K_S_fa: float = 0.4         # kg COD/m3
    K_I_h2_fa: float = 5.0e-6   # kg COD/m3

    k_m_c4: float = 20.0        # d^-1
    K_S_c4: float = 0.2         # kg COD/m3
    K_I_h2_c4: float = 1.0e-5   # kg COD/m3

    k_m_pro: float = 13.0       # d^-1
    K_S_pro: float = 0.1        # kg COD/m3
    K_I_h2_pro: float = 3.5e-6  # kg COD/m3

    k_m_ac: float = 8.0         # d^-1
    K_S_ac: float = 0.15        # kg COD/m3
    K_I_nh3: float = 0.0018     # M
    pH_UL_ac: float = 7.0
    pH_LL_ac: float = 6.0

    k_m_h2: float = 35.0        # d^-1
    K_S_h2: float = 7.0e-6      # kg COD/m3
    pH_UL_h2: float = 6.0
    pH_LL_h2: float = 5.0

    # Biomass decay rates [d^-1]
    k_dec_Xsu: float = 0.02
    k_dec_Xaa: float = 0.02
    k_dec_Xfa: float = 0.02
    k_dec_Xc4: float = 0.02
    k_dec_Xpro: float = 0.02
    k_dec_Xac: float = 0.02
    k_dec_Xh2: float = 0.02

    # Acid-base kinetic rates [M^-1 d^-1]
    k_AB_va: float = 1.0e10
    k_AB_bu: float = 1.0e10
    k_AB_pro: float = 1.0e10
    k_AB_ac: float = 1.0e10
    k_AB_co2: float = 1.0e10
    k_AB_IN: float = 1.0e10

    # Gas transfer & gas flow
    k_p: float = 5.0e4          # m3 / (d * bar)
    k_La: float = 200.0         # d^-1

    # Derived temperature-corrected equilibrium & Henry constants
    @property
    def K_w(self) -> float:
        return 1.0e-14 * float(np.exp(55900.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op)))

    @property
    def K_a_va(self) -> float:
        return 10.0 ** (-4.86)

    @property
    def K_a_bu(self) -> float:
        return 10.0 ** (-4.82)

    @property
    def K_a_pro(self) -> float:
        return 10.0 ** (-4.88)

    @property
    def K_a_ac(self) -> float:
        return 10.0 ** (-4.76)

    @property
    def K_a_co2(self) -> float:
        return (10.0 ** (-6.35)) * float(
            np.exp(7646.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op))
        )

    @property
    def K_a_IN(self) -> float:
        return (10.0 ** (-9.25)) * float(
            np.exp(51965.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op))
        )

    @property
    def p_gas_h2o(self) -> float:
        return 0.0313 * float(np.exp(5290.0 * (1.0 / self.T_base - 1.0 / self.T_op)))

    @property
    def K_H_co2(self) -> float:
        return 0.035 * float(np.exp(-19410.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op)))

    @property
    def K_H_ch4(self) -> float:
        return 0.0014 * float(np.exp(-14240.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op)))

    @property
    def K_H_h2(self) -> float:
        return 7.8e-4 * float(np.exp(-4180.0 / (100.0 * self.R) * (1.0 / self.T_base - 1.0 / self.T_op)))

    def to_array(self) -> np.ndarray:
        """Pack all parameters (including temperature-corrected constants) into a float64 vector for Numba."""
        return np.array(
            [
                self.V_liq,          # 0
                self.V_gas,          # 1
                self.T_op,           # 2
                self.P_atm,          # 3
                self.R,              # 4
                self.f_sI_xc,        # 5
                self.f_xI_xc,        # 6
                self.f_ch_xc,        # 7
                self.f_pr_xc,        # 8
                self.f_li_xc,        # 9
                self.f_fa_li,        # 10
                self.f_h2_su,        # 11
                self.f_bu_su,        # 12
                self.f_pro_su,       # 13
                self.f_ac_su,        # 14
                self.f_h2_aa,        # 15
                self.f_va_aa,        # 16
                self.f_bu_aa,        # 17
                self.f_pro_aa,       # 18
                self.f_ac_aa,        # 19
                self.N_xc,           # 20
                self.N_I,            # 21
                self.N_aa,           # 22
                self.N_bac,          # 23
                self.C_xc,           # 24
                self.C_sI,           # 25
                self.C_ch,           # 26
                self.C_pr,           # 27
                self.C_li,           # 28
                self.C_xI,           # 29
                self.C_su,           # 30
                self.C_aa,           # 31
                self.C_fa,           # 32
                self.C_va,           # 33
                self.C_bu,           # 34
                self.C_pro,          # 35
                self.C_ac,           # 36
                self.C_ch4,          # 37
                self.C_bac,          # 38
                self.Y_su,           # 39
                self.Y_aa,           # 40
                self.Y_fa,           # 41
                self.Y_c4,           # 42
                self.Y_pro,          # 43
                self.Y_ac,           # 44
                self.Y_h2,           # 45
                self.k_dis,          # 46
                self.k_hyd_ch,       # 47
                self.k_hyd_pr,       # 48
                self.k_hyd_li,       # 49
                self.K_S_IN,         # 50
                self.k_m_su,         # 51
                self.K_S_su,         # 52
                self.pH_UL_aa,       # 53
                self.pH_LL_aa,       # 54
                self.k_m_aa,         # 55
                self.K_S_aa,         # 56
                self.k_m_fa,         # 57
                self.K_S_fa,         # 58
                self.K_I_h2_fa,      # 59
                self.k_m_c4,         # 60
                self.K_S_c4,         # 61
                self.K_I_h2_c4,      # 62
                self.k_m_pro,        # 63
                self.K_S_pro,        # 64
                self.K_I_h2_pro,     # 65
                self.k_m_ac,         # 66
                self.K_S_ac,         # 67
                self.K_I_nh3,        # 68
                self.pH_UL_ac,       # 69
                self.pH_LL_ac,       # 70
                self.k_m_h2,         # 71
                self.K_S_h2,         # 72
                self.pH_UL_h2,       # 73
                self.pH_LL_h2,       # 74
                self.k_dec_Xsu,      # 75
                self.k_dec_Xaa,      # 76
                self.k_dec_Xfa,      # 77
                self.k_dec_Xc4,      # 78
                self.k_dec_Xpro,     # 79
                self.k_dec_Xac,      # 80
                self.k_dec_Xh2,      # 81
                self.k_AB_va,        # 82
                self.k_AB_bu,        # 83
                self.k_AB_pro,       # 84
                self.k_AB_ac,        # 85
                self.k_AB_co2,       # 86
                self.k_AB_IN,        # 87
                self.k_p,            # 88
                self.k_La,           # 89
                self.K_w,            # 90
                self.K_a_va,         # 91
                self.K_a_bu,         # 92
                self.K_a_pro,        # 93
                self.K_a_ac,         # 94
                self.K_a_co2,        # 95
                self.K_a_IN,         # 96
                self.p_gas_h2o,      # 97
                self.K_H_co2,        # 98
                self.K_H_ch4,        # 99
                self.K_H_h2,         # 100
            ],
            dtype=np.float64,
        )


DEFAULT_PARAMS = ADM1Params()

# BSM2 constant influent flow rate [m3/d]
BSM2_Q_IN: float = 170.0

# BSM2 constant influent concentrations (states 0..25)
BSM2_INFLUENT: np.ndarray = np.array(
    [
        # Soluble (0..11)
        0.01,     # S_su
        0.001,    # S_aa
        0.001,    # S_fa
        0.001,    # S_va
        0.001,    # S_bu
        0.001,    # S_pro
        0.001,    # S_ac
        1.0e-8,   # S_h2 (Rosen & Jeppsson 2006 BSM2: 1e-8 kg COD/m3)
        1.0e-5,   # S_ch4 (Rosen & Jeppsson 2006 BSM2: 1e-5 kg COD/m3)
        0.04,     # S_IC
        0.01,     # S_IN
        0.02,     # S_I
        # Particulate (12..23)
        2.0,      # X_xc
        5.0,      # X_ch
        20.0,     # X_pr
        5.0,      # X_li
        0.0,      # X_su
        0.01,     # X_aa
        0.01,     # X_fa
        0.01,     # X_c4
        0.01,     # X_pro
        0.01,     # X_ac
        0.01,     # X_h2
        25.0,     # X_I
        # Ions (24..25)
        0.04,     # S_cat
        0.02,     # S_an
    ],
    dtype=np.float64,
)

# BSM2 default initial conditions (from Rosen & Jeppsson 2006 / Sadrimajd et al. 2021)
BSM2_INITIAL_STATE: np.ndarray = np.array(
    [
        0.012,     # S_su
        0.0053,    # S_aa
        0.099,     # S_fa
        0.012,     # S_va
        0.013,     # S_bu
        0.016,     # S_pro
        0.20,      # S_ac
        2.30e-7,   # S_h2
        0.055,     # S_ch4
        0.15,      # S_IC
        0.13,      # S_IN
        0.33,      # S_I
        0.31,      # X_xc
        0.028,     # X_ch
        0.10,      # X_pr
        0.029,     # X_li
        0.42,      # X_su
        1.18,      # X_aa
        0.24,      # X_fa
        0.43,      # X_c4
        0.14,      # X_pro
        0.76,      # X_ac
        0.32,      # X_h2
        25.6,      # X_I
        0.04,      # S_cat
        0.02,      # S_an
        0.011,     # S_va_ion
        0.013,     # S_bu_ion
        0.016,     # S_pro_ion
        0.20,      # S_ac_ion
        0.14,      # S_hco3_ion
        0.0041,    # S_nh3
        1.02e-5,   # S_gas_h2
        1.63,      # S_gas_ch4
        0.014,     # S_gas_co2
    ],
    dtype=np.float64,
)

# Published BSM2-ADM1 steady-state reference values (Rosen & Jeppsson 2006; Sadrimajd et al. 2021 Tables 2-4)
BSM2_STEADY_STATE_REF: dict[str, float] = {
    "S_su": 0.01195482971696,
    "S_aa": 0.00531474017163,
    "S_fa": 0.09862140093080,
    "S_va": 0.01162500646386,
    "S_bu": 0.01325072966627,
    "S_pro": 0.01578366628454,
    "S_ac": 0.19762971693755,
    "S_h2": 0.00000023594510,
    "S_ch4": 0.05508877644596,
    "S_IC": 0.15267787062633,
    "S_IN": 0.13022981580368,
    "S_I": 0.32869766372153,
    "X_xc": 0.30869766372153,
    "X_ch": 0.02794724043504,
    "X_pr": 0.10257410610668,
    "X_li": 0.02948304970729,
    "X_su": 0.42016598245457,
    "X_aa": 1.17917179892370,
    "X_fa": 0.24303534471944,
    "X_c4": 0.43192110563598,
    "X_pro": 0.13730590893395,
    "X_ac": 0.76056265831322,
    "X_h2": 0.31702295336127,
    "X_I": 25.61739532744300,
    "S_cat": 0.04,
    "S_an": 0.02,
    "S_va_ion": 0.01159624707260,
    "S_bu_ion": 0.01322082624850,
    "S_pro_ion": 0.01574278319160,
    "S_ac_ion": 0.19724115543650,
    "S_hco3_ion": 0.14277747939210,
    "S_nh3": 0.00409092845840,
    "S_gas_h2": 0.00001024103560,
    "S_gas_ch4": 1.62560720998142,
    "S_gas_co2": 0.01415053467840,
    # Derived reference quantities
    "S_H_ion": 0.00000003423440,
    "S_co2": 0.00990039123430,
    "S_nh4_ion": 0.12613888734520,
}

# Indices of all COD-carrying liquid states (excluding S_IC, S_IN, S_cat, S_an, dissociated ions, gas)
COD_LIQUID_INDICES: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
)
