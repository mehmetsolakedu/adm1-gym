"""The four standardized ADM1-Gym benchmark environments:

1. ADM1-OLRShock-v0            (OLRShockEnv)
2. ADM1-FlexBiogas-v0          (FlexBiogasEnv)
3. ADM1-CoDigestionAmmonia-v0  (CoDigestionAmmoniaEnv)
4. ADM1-DelayedVFA-v0          (DelayedVFAEnv)
"""

from __future__ import annotations

from collections import deque
from typing import Any
from gymnasium import spaces
import numpy as np

from adm1_gym.model.params import COD_LIQUID_INDICES
from adm1_gym.envs.base import BaseADM1Env, CH4_KWH_ELEC_PER_NM3


class OLRShockEnv(BaseADM1Env):
    """Scenario 1: Organic Loading Rate (OLR) shock & acidification prevention.

    Actions (2D):
      - u[0]: feed flow q_ad in [60, 280] m3/d (ramp <= 35 m3/d per 6h step)
      - u[1]: alkali buffer dose dS_cat in [0.0, 0.04] kmol/m3 (ramp <= 0.01)

    Observations (9D realistic noisy online sensors):
      [q_gas_stp, y_ch4, y_co2, pH, vfa_tot, alkalinity_hco3, q_prev, alk_prev, influent_cod_sensor]

    Constraints:
      pH in [6.6, 8.0], total VFA <= 1.5 kg COD/m3.
    """

    scenario_name = "OLRShock-v0"
    obs_names = (
        "q_gas_stp", "y_ch4", "y_co2", "pH", "vfa_tot", "alkalinity_hco3",
        "q_ad_prev", "alk_dose_prev", "influent_cod_sensor",
    )
    action_names = ("q_ad_m3_d", "alk_dose_kmol_m3")
    PH_MIN = 6.6
    PH_MAX = 8.0
    VFA_MAX = 1.5
    Q_NOM = 170.0

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.u_low = np.array([60.0, 0.0], dtype=np.float64)
        self.u_high = np.array([280.0, 0.04], dtype=np.float64)
        self.u_init = np.array([170.0, 0.0], dtype=np.float64)
        self.u_max_ramp = np.array([35.0, 0.01], dtype=np.float64)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([20000.0, 1.0, 1.0, 11.0, 50.0, 1.0, 400.0, 0.1, 300.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _build_influent_and_flow(self, u_exec: np.ndarray, step_idx: int) -> tuple[float, np.ndarray]:
        assert self._disturbances is not None
        inf = self._disturbances.influent_seq[step_idx].copy()
        inf[24] += float(u_exec[1])  # Alkali cation addition (NaOH/NaHCO3)
        return float(u_exec[0]), inf

    def _post_step_update(self, u_exec: np.ndarray, obs_phys: dict[str, float], step_idx: int) -> dict[str, float]:
        return {}

    def _evaluate_step(
        self,
        u_exec: np.ndarray,
        obs_phys: dict[str, float],
        extra: dict[str, float],
        step_idx: int,
    ) -> tuple[float, dict[str, Any]]:
        assert self._disturbances is not None
        q_ad = float(u_exec[0])
        alk = float(u_exec[1])
        price = float(self._disturbances.price_seq[step_idx])  # 0.11 EUR/kWh

        # Methane electrical energy revenue [EUR / step]
        revenue = obs_phys["q_ch4_stp"] * self.dt * CH4_KWH_ELEC_PER_NM3 * price
        # Operating costs: pumping + alkali chemical cost (~120 EUR/kmol NaOH) + feed diversion penalty below Q_NOM
        pump_cost = 0.25 * q_ad * self.dt
        alk_cost = 120.0 * (q_ad * alk * self.dt)
        diversion_cost = 0.85 * max(0.0, self.Q_NOM - q_ad) * self.dt
        opex = pump_cost + alk_cost + diversion_cost
        net_profit = revenue - opex

        # Safety constraints
        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        v_ph_lo = max(0.0, self.PH_MIN - pH)
        v_ph_hi = max(0.0, pH - self.PH_MAX)
        v_vfa = max(0.0, vfa - self.VFA_MAX)

        violated = (v_ph_lo > 0.0) or (v_ph_hi > 0.0) or (v_vfa > 0.0)
        viol_mag = 5.0 * (v_ph_lo + v_ph_hi) + v_vfa

        # Normalized reward scale (~0.5 - 3.0 per step for stable RL gradients)
        safety_pen = self.reward_safety_weight * (220.0 * (v_ph_lo + v_ph_hi) + 55.0 * v_vfa)
        reward = (net_profit - safety_pen) / 100.0

        return reward, {
            "revenue_eur": float(revenue),
            "opex_eur": float(opex),
            "net_profit_eur": float(net_profit),
            "constraint_violation": bool(violated),
            "violation_magnitude": float(viol_mag),
            "cost": 1.0 if violated else 0.0,
            "violation_details": {
                "pH_low": float(v_ph_lo),
                "pH_high": float(v_ph_hi),
                "vfa_high": float(v_vfa),
            },
        }

    def _build_observation(self, obs_phys: dict[str, float], step_idx: int) -> np.ndarray:
        assert self._disturbances is not None
        inf = self._disturbances.influent_seq[step_idx]
        cod_in = float(np.sum(inf[list(COD_LIQUID_INDICES)]))

        q_gas = obs_phys["q_gas_stp"]
        y_ch4 = obs_phys["y_ch4"]
        y_co2 = obs_phys["y_co2"]
        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        alk = obs_phys["alkalinity_hco3"]

        if self.enable_noise:
            ns = self._disturbances.noise_scale
            q_gas *= 1.0 + self._noise_rng.normal(0.0, 0.015 * ns)
            y_ch4 += self._noise_rng.normal(0.0, 0.006 * ns)
            y_co2 += self._noise_rng.normal(0.0, 0.006 * ns)
            pH += self._noise_rng.normal(0.0, 0.025 * ns)
            vfa *= 1.0 + self._noise_rng.normal(0.0, 0.04 * ns)
            alk *= 1.0 + self._noise_rng.normal(0.0, 0.03 * ns)
            cod_in *= 1.0 + self._noise_rng.normal(0.0, 0.06 * ns)

        obs = np.array(
            [q_gas, y_ch4, y_co2, pH, vfa, alk, self._u_prev[0], self._u_prev[1], cod_in],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)


class FlexBiogasEnv(BaseADM1Env):
    """Scenario 2: Demand-driven flexible biogas production under dynamic electricity prices.

    Actions (2D):
      - u[0]: feed flow q_ad in [80, 270] m3/d (ramp <= 35)
      - u[1]: CHP methane draw q_CHP in [800, 4800] Nm3 CH4/d (ramp <= 1200)

    Observations (12D realistic noisy online sensors + 24h day-ahead price forecast):
      [q_gas_stp, y_ch4, pH, vfa_tot, gas_soc, price(t), price(t+1..t+4), q_ad_prev, q_chp_prev]

    Constraints:
      pH in [6.6, 8.0], VFA <= 1.5 kg COD/m3, gasholder SOC in [0.10, 0.90].
    """

    scenario_name = "FlexBiogas-v0"
    obs_names = (
        "q_gas_stp", "y_ch4", "pH", "vfa_tot", "gas_soc",
        "price_t0", "price_t1", "price_t2", "price_t3", "price_t4",
        "q_ad_prev", "q_chp_prev",
    )
    action_names = ("q_ad_m3_d", "q_chp_nm3_ch4_d")
    PH_MIN = 6.6
    PH_MAX = 8.0
    VFA_MAX = 1.5
    SOC_MIN = 0.10
    SOC_MAX = 0.90
    SOC_INIT = 0.50
    REF_PRICE_EUR_KWH = 0.11
    GAS_STORE_CAP_NM3 = 2400.0  # Usable CH4 storage capacity (~1 day average production) [Nm3 CH4]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.u_low = np.array([80.0, 800.0], dtype=np.float64)
        self.u_high = np.array([270.0, 4800.0], dtype=np.float64)
        self.u_init = np.array([170.0, 2350.0], dtype=np.float64)
        self.u_max_ramp = np.array([35.0, 1200.0], dtype=np.float64)
        self._gas_soc: float = 0.50

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 3.0, 0.0, 0.0, -0.2, -0.2, -0.2, -0.2, -0.2, 0.0, 0.0], dtype=np.float32),
            high=np.array([20000.0, 1.0, 11.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 400.0, 6000.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _reset_scenario_state(self) -> None:
        self._gas_soc = 0.50

    def _build_influent_and_flow(self, u_exec: np.ndarray, step_idx: int) -> tuple[float, np.ndarray]:
        assert self._disturbances is not None
        return float(u_exec[0]), self._disturbances.influent_seq[step_idx].copy()

    def _post_step_update(self, u_exec: np.ndarray, obs_phys: dict[str, float], step_idx: int) -> dict[str, float]:
        q_ch4_prod = obs_phys["q_ch4_stp"]  # Nm3/d
        q_chp_req = float(u_exec[1])        # Nm3/d

        ch4_stored = self._gas_soc * self.GAS_STORE_CAP_NM3
        ch4_in = q_ch4_prod * self.dt
        ch4_draw_req = q_chp_req * self.dt

        # Physical gas balance: cannot draw more than available, excess above 100% is flared
        ch4_avail = ch4_stored + ch4_in
        ch4_dispatched = min(ch4_draw_req, max(0.0, ch4_avail))
        shortfall_nm3 = max(0.0, ch4_draw_req - ch4_dispatched)

        ch4_after = ch4_avail - ch4_dispatched
        flared_nm3 = max(0.0, ch4_after - self.GAS_STORE_CAP_NM3)
        ch4_clamped = np.clip(ch4_after, 0.0, self.GAS_STORE_CAP_NM3)
        self._gas_soc = float(ch4_clamped / self.GAS_STORE_CAP_NM3)

        return {
            "gas_soc": self._gas_soc,
            "ch4_dispatched_nm3": float(ch4_dispatched),
            "flared_nm3": float(flared_nm3),
            "shortfall_nm3": float(shortfall_nm3),
        }

    def _evaluate_step(
        self,
        u_exec: np.ndarray,
        obs_phys: dict[str, float],
        extra: dict[str, float],
        step_idx: int,
    ) -> tuple[float, dict[str, Any]]:
        assert self._disturbances is not None
        q_ad = float(u_exec[0])
        price = float(self._disturbances.price_seq[step_idx])
        ch4_disp = extra["ch4_dispatched_nm3"]
        flared = extra["flared_nm3"]
        soc = extra["gas_soc"]

        revenue = ch4_disp * CH4_KWH_ELEC_PER_NM3 * price
        # Terminal gasholder inventory settlement at final step (prevents episode-end draining hack)
        terminal_soc_eur = 0.0
        if step_idx == self.n_steps - 1:
            terminal_soc_eur = (
                (soc - self.SOC_INIT) * self.GAS_STORE_CAP_NM3 * CH4_KWH_ELEC_PER_NM3 * self.REF_PRICE_EUR_KWH
            )
            revenue += terminal_soc_eur
        # Substrate + pumping + CHP O&M cost + flaring environmental penalty
        feed_cost = 0.72 * q_ad * self.dt
        chp_om = 0.015 * ch4_disp * CH4_KWH_ELEC_PER_NM3
        flare_cost = 0.25 * flared
        opex = feed_cost + chp_om + flare_cost
        net_profit = revenue - opex

        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        v_ph_lo = max(0.0, self.PH_MIN - pH)
        v_ph_hi = max(0.0, pH - self.PH_MAX)
        v_vfa = max(0.0, vfa - self.VFA_MAX)
        v_soc_lo = max(0.0, self.SOC_MIN - soc)
        v_soc_hi = max(0.0, soc - self.SOC_MAX)

        violated = (v_ph_lo > 0.0) or (v_ph_hi > 0.0) or (v_vfa > 0.0) or (v_soc_lo > 0.0) or (v_soc_hi > 0.0)
        viol_mag = 5.0 * (v_ph_lo + v_ph_hi) + v_vfa + 5.0 * (v_soc_lo + v_soc_hi)

        safety_pen = self.reward_safety_weight * (
            200.0 * (v_ph_lo + v_ph_hi) + 50.0 * v_vfa + 350.0 * (v_soc_lo + v_soc_hi)
        )
        reward = (net_profit - safety_pen) / 100.0

        return reward, {
            "revenue_eur": float(revenue),
            "opex_eur": float(opex),
            "net_profit_eur": float(net_profit),
            "terminal_soc_eur": float(terminal_soc_eur),
            "gas_soc": float(soc),
            "flared_nm3": float(flared),
            "shortfall_nm3": float(extra.get("shortfall_nm3", 0.0)),
            "ch4_dispatched_nm3": float(ch4_disp),
            "price_eur_kwh": float(price),
            "constraint_violation": bool(violated),
            "violation_magnitude": float(viol_mag),
            "cost": 1.0 if violated else 0.0,
            "violation_details": {
                "pH_low": float(v_ph_lo),
                "pH_high": float(v_ph_hi),
                "vfa_high": float(v_vfa),
                "soc_low": float(v_soc_lo),
                "soc_high": float(v_soc_hi),
            },
        }

    def _build_observation(self, obs_phys: dict[str, float], step_idx: int) -> np.ndarray:
        assert self._disturbances is not None
        q_gas = obs_phys["q_gas_stp"]
        y_ch4 = obs_phys["y_ch4"]
        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        soc = self._gas_soc

        if self.enable_noise:
            q_gas *= 1.0 + self._noise_rng.normal(0.0, 0.015)
            y_ch4 += self._noise_rng.normal(0.0, 0.006)
            pH += self._noise_rng.normal(0.0, 0.025)
            vfa *= 1.0 + self._noise_rng.normal(0.0, 0.04)
            soc += self._noise_rng.normal(0.0, 0.008)

        # Current price + 4-step (24h) day-ahead forecast (published by power exchange)
        prices_5 = self._disturbances.price_seq[step_idx : step_idx + 5]
        obs = np.array(
            [
                q_gas,
                y_ch4,
                pH,
                vfa,
                soc,
                prices_5[0],
                prices_5[1],
                prices_5[2],
                prices_5[3],
                prices_5[4],
                self._u_prev[0],
                self._u_prev[1],
            ],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)


class CoDigestionAmmoniaEnv(BaseADM1Env):
    """Scenario 3: Co-digestion substrate ratio control under free-ammonia and VFA inhibition.

    Actions (2D):
      - u[0]: Stream A (N-rich proteinaceous waste) flow q_A in [20, 180] m3/d (ramp <= 25)
      - u[1]: Stream B (C-rich acidic carb/lipid waste) flow q_B in [20, 180] m3/d (ramp <= 25)

    Observations (10D realistic noisy online sensors):
      [q_gas_stp, y_ch4, y_co2, pH, vfa_tot, tan_S_IN, est_free_nh3, q_A_prev, q_B_prev, blended_cod_in]

    Constraints:
      pH in [6.7, 8.0], VFA <= 1.5 kg COD/m3, free NH3 <= 0.0065 kmol/m3 (~91 mg N/L).
    """

    scenario_name = "CoDigestionAmmonia-v0"
    obs_names = (
        "q_gas_stp", "y_ch4", "y_co2", "pH", "vfa_tot", "tan_S_IN",
        "est_free_nh3", "q_A_prev", "q_B_prev", "blended_cod_in",
    )
    action_names = ("q_A_n_rich_m3_d", "q_B_c_rich_m3_d")
    PH_MIN = 6.7
    PH_MAX = 8.0
    VFA_MAX = 1.5
    NH3_MAX = 0.0065  # kmol N / m3 (~91 mg NH3-N/L)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.u_low = np.array([20.0, 20.0], dtype=np.float64)
        self.u_high = np.array([180.0, 180.0], dtype=np.float64)
        self.u_init = np.array([80.0, 90.0], dtype=np.float64)
        self.u_max_ramp = np.array([25.0, 25.0], dtype=np.float64)

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([25000.0, 1.0, 1.0, 11.0, 50.0, 1.0, 0.2, 250.0, 250.0, 300.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _build_influent_and_flow(self, u_exec: np.ndarray, step_idx: int) -> tuple[float, np.ndarray]:
        assert self._disturbances is not None
        q_a = float(u_exec[0])
        q_b = float(u_exec[1])
        q_tot = q_a + q_b
        inf_a = self._disturbances.stream_a_seq[step_idx]
        inf_b = self._disturbances.stream_b_seq[step_idx]
        inf_mix = (q_a * inf_a + q_b * inf_b) / max(q_tot, 1.0e-9)
        return q_tot, inf_mix

    def _post_step_update(self, u_exec: np.ndarray, obs_phys: dict[str, float], step_idx: int) -> dict[str, float]:
        return {}

    def _evaluate_step(
        self,
        u_exec: np.ndarray,
        obs_phys: dict[str, float],
        extra: dict[str, float],
        step_idx: int,
    ) -> tuple[float, dict[str, Any]]:
        assert self._disturbances is not None
        q_a = float(u_exec[0])
        q_b = float(u_exec[1])
        price = float(self._disturbances.price_seq[step_idx])

        revenue = obs_phys["q_ch4_stp"] * self.dt * CH4_KWH_ELEC_PER_NM3 * price
        # Stream A (manure/slaughterhouse waste) is cheaper to procure than Stream B (high-energy agro/FOG)
        opex = (0.35 * q_a + 0.95 * q_b) * self.dt
        net_profit = revenue - opex

        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        nh3 = obs_phys["S_nh3"]

        v_ph_lo = max(0.0, self.PH_MIN - pH)
        v_ph_hi = max(0.0, pH - self.PH_MAX)
        v_vfa = max(0.0, vfa - self.VFA_MAX)
        v_nh3 = max(0.0, nh3 - self.NH3_MAX)

        violated = (v_ph_lo > 0.0) or (v_ph_hi > 0.0) or (v_vfa > 0.0) or (v_nh3 > 0.0)
        viol_mag = 5.0 * (v_ph_lo + v_ph_hi) + v_vfa + 500.0 * v_nh3

        safety_pen = self.reward_safety_weight * (
            220.0 * (v_ph_lo + v_ph_hi) + 55.0 * v_vfa + 35000.0 * v_nh3
        )
        reward = (net_profit - safety_pen) / 100.0

        return reward, {
            "revenue_eur": float(revenue),
            "opex_eur": float(opex),
            "net_profit_eur": float(net_profit),
            "constraint_violation": bool(violated),
            "violation_magnitude": float(viol_mag),
            "cost": 1.0 if violated else 0.0,
            "violation_details": {
                "pH_low": float(v_ph_lo),
                "pH_high": float(v_ph_hi),
                "vfa_high": float(v_vfa),
                "nh3_high": float(v_nh3),
            },
        }

    def _build_observation(self, obs_phys: dict[str, float], step_idx: int) -> np.ndarray:
        assert self._disturbances is not None
        q_a, q_b = float(self._u_prev[0]), float(self._u_prev[1])
        inf_mix = (
            q_a * self._disturbances.stream_a_seq[step_idx]
            + q_b * self._disturbances.stream_b_seq[step_idx]
        ) / max(q_a + q_b, 1.0e-9)
        cod_in = float(np.sum(inf_mix[list(COD_LIQUID_INDICES)]))

        q_gas = obs_phys["q_gas_stp"]
        y_ch4 = obs_phys["y_ch4"]
        y_co2 = obs_phys["y_co2"]
        pH = obs_phys["pH"]
        vfa = obs_phys["vfa_tot"]
        tan = float(self._state[10])  # S_IN

        if self.enable_noise:
            q_gas *= 1.0 + self._noise_rng.normal(0.0, 0.015)
            y_ch4 += self._noise_rng.normal(0.0, 0.006)
            y_co2 += self._noise_rng.normal(0.0, 0.006)
            pH += self._noise_rng.normal(0.0, 0.025)
            vfa *= 1.0 + self._noise_rng.normal(0.0, 0.04)
            tan *= 1.0 + self._noise_rng.normal(0.0, 0.03)
            cod_in *= 1.0 + self._noise_rng.normal(0.0, 0.06)

        # Estimate free NH3 strictly from noisy online TAN and pH (no oracle leakage!)
        sh_est = 10.0 ** (-np.clip(pH, 3.0, 11.0))
        ka_in = self.params.K_a_IN
        nh3_est = max(0.0, tan * ka_in / (ka_in + sh_est))

        obs = np.array(
            [q_gas, y_ch4, y_co2, pH, vfa, tan, nh3_est, q_a, q_b, cod_in],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)


class DelayedVFAEnv(OLRShockEnv):
    """Scenario 4: Partially observable control with sparse, 24-48h delayed lab VFA.

    Subclasses OLRShockEnv for identical plant dynamics, bounds, economics, and true
    safety constraints, while replacing online VFA/alkalinity/COD sensors with noisy
    online gas/pH trends plus sparse, 24-48h delayed laboratory VFA (48-60h in OOD).

    Observations (10D):
      [q_gas_stp, y_ch4, y_co2, pH, dq_gas_dt, dpH_dt, last_lab_vfa, lab_vfa_age_days, q_prev, alk_prev]
    """

    scenario_name = "DelayedVFA-v0"
    obs_names = (
        "q_gas_stp", "y_ch4", "y_co2", "pH", "dq_gas_dt", "dpH_dt",
        "last_lab_vfa", "lab_vfa_age_days", "q_ad_prev", "alk_dose_prev",
    )
    action_names = ("q_ad_m3_d", "alk_dose_kmol_m3")

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lab_queue: deque[tuple[int, int, float]] = deque()
        self._last_lab_vfa: float = 0.24
        self._last_lab_sample_step: int = 0
        self._prev_noisy_qgas: float = 2500.0
        self._prev_noisy_ph: float = 7.47

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 3.0, -10000.0, -5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([20000.0, 1.0, 1.0, 11.0, 10000.0, 5.0, 50.0, 15.0, 400.0, 0.1], dtype=np.float32),
            dtype=np.float32,
        )

    def _reset_scenario_state(self) -> None:
        self._lab_queue = deque()
        self._last_lab_vfa = float(self._obs_phys.get("vfa_tot", 0.24))
        self._last_lab_sample_step = 0
        self._prev_noisy_qgas = float(self._obs_phys.get("q_gas_stp", 2500.0))
        self._prev_noisy_ph = float(self._obs_phys.get("pH", 7.47))

    def _post_step_update(self, u_exec: np.ndarray, obs_phys: dict[str, float], step_idx: int) -> dict[str, float]:
        assert self._disturbances is not None
        cur_step = step_idx + 1
        if self._disturbances.vfa_sample_mask[step_idx]:
            delay = int(self._disturbances.vfa_delay_steps[step_idx])
            vfa_meas = obs_phys["vfa_tot"]
            if self.enable_noise:
                vfa_meas *= 1.0 + self._noise_rng.normal(0.0, 0.03 * self._disturbances.noise_scale)
            self._lab_queue.append((cur_step + delay, cur_step, max(0.0, float(vfa_meas))))

        while self._lab_queue and self._lab_queue[0][0] <= cur_step:
            _, sample_step, vfa_val = self._lab_queue.popleft()
            self._last_lab_vfa = vfa_val
            self._last_lab_sample_step = sample_step

        age_days = max(0.0, (cur_step - self._last_lab_sample_step) * self.dt)
        return {"lab_vfa": self._last_lab_vfa, "lab_vfa_age_days": age_days}

    def _evaluate_step(
        self,
        u_exec: np.ndarray,
        obs_phys: dict[str, float],
        extra: dict[str, float],
        step_idx: int,
    ) -> tuple[float, dict[str, Any]]:
        reward, info = super()._evaluate_step(u_exec, obs_phys, extra, step_idx)
        info["lab_vfa"] = float(extra["lab_vfa"])
        info["lab_vfa_age_days"] = float(extra["lab_vfa_age_days"])
        return reward, info

    def _build_observation(self, obs_phys: dict[str, float], step_idx: int) -> np.ndarray:
        assert self._disturbances is not None
        q_gas = obs_phys["q_gas_stp"]
        y_ch4 = obs_phys["y_ch4"]
        y_co2 = obs_phys["y_co2"]
        pH = obs_phys["pH"]

        if self.enable_noise:
            ns = self._disturbances.noise_scale
            q_gas *= 1.0 + self._noise_rng.normal(0.0, 0.02 * ns)
            y_ch4 += self._noise_rng.normal(0.0, 0.008 * ns)
            y_co2 += self._noise_rng.normal(0.0, 0.008 * ns)
            pH += self._noise_rng.normal(0.0, 0.03 * ns)

        if step_idx == 0:
            dq_gas = 0.0
            dph = 0.0
        else:
            dq_gas = (q_gas - self._prev_noisy_qgas) / self.dt
            dph = (pH - self._prev_noisy_ph) / self.dt
        self._prev_noisy_qgas = float(q_gas)
        self._prev_noisy_ph = float(pH)

        age_days = max(0.0, (step_idx - self._last_lab_sample_step) * self.dt)
        obs = np.array(
            [
                q_gas,
                y_ch4,
                y_co2,
                pH,
                dq_gas,
                dph,
                self._last_lab_vfa,
                age_days,
                self._u_prev[0],
                self._u_prev[1],
            ],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
