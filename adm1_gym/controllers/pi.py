"""Classical industrial PI + cascade controllers using realistic noisy observations only.

API isolation invariant (v0.2.0 / v1.5):
  Realistic controllers accept ONLY `(obs, PlantPublicSpec)` and fail fast with
  `TypeError` if passed a Gymnasium `Env` instance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from adm1_gym.envs.public_spec import PlantPublicSpec


class BaseController(ABC):
    """Common interface for all benchmark controllers."""

    name: str = "Base"
    is_privileged: bool = False

    def reset(self) -> None:
        """Reset any internal controller memory (integrators, filters, warm starts)."""

    @abstractmethod
    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        """Return normalized action in [-1, 1]^2 using ONLY `(obs, PlantPublicSpec)`."""


class PIController(BaseController):
    """Scenario-tailored industrial PI + supervisory cascade controller (obs + PlantPublicSpec only)."""

    name = "PI"
    is_privileged = False

    def __init__(self, scenario: str, dt: float = 0.25) -> None:
        self.scenario = scenario.removeprefix("ADM1-")
        self.dt = float(dt)
        self._int_1: float = 0.0
        self._int_2: float = 0.0

    def reset(self) -> None:
        self._int_1 = 0.0
        self._int_2 = 0.0

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        if not isinstance(spec, PlantPublicSpec):
            raise TypeError(
                f"PIController requires immutable PlantPublicSpec (got {type(spec).__name__}); "
                "passing Env or info instances to realistic controllers is forbidden."
            )
        if self.scenario == "OLRShock-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, vfa, alk, q_prev, alk_prev, cod_in]
            pH, vfa, alk, cod_in = float(obs[3]), float(obs[4]), float(obs[5]), float(obs[8])
            err_vfa = 0.65 - vfa
            self._int_1 = float(np.clip(self._int_1 + err_vfa * self.dt, -1.5, 1.5))
            q_cmd = 185.0 + 90.0 * err_vfa + 35.0 * self._int_1
            if cod_in > 85.0:
                q_cmd -= 1.0 * (cod_in - 85.0)
            if pH < 7.0:
                q_cmd -= 160.0 * (7.0 - pH)

            err_ph = max(0.0, 7.05 - pH) + 0.25 * max(0.0, vfa - 0.90) + 0.8 * max(0.0, 0.08 - alk)
            self._int_2 = float(np.clip(self._int_2 + (err_ph - 0.08) * self.dt, 0.0, 0.5))
            alk_cmd = 0.055 * err_ph + 0.03 * self._int_2
            u = np.array([q_cmd, alk_cmd], dtype=np.float64)

        elif self.scenario == "FlexBiogas-v0":
            # obs: [q_gas, y_ch4, pH, vfa, soc, p0, p1, p2, p3, p4, q_ad_prev, q_chp_prev]
            q_gas, y_ch4, pH, vfa, soc = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
            p_now = float(obs[5])
            p_mean = float(np.mean(obs[5:10]))
            ch4_prod = q_gas * np.clip(y_ch4, 0.45, 0.78)

            err_soc = soc - 0.50
            self._int_1 = float(np.clip(self._int_1 + err_soc * self.dt, -0.5, 0.5))
            price_term = 1650.0 * np.tanh((p_now - p_mean) / 0.045)
            q_chp = ch4_prod + price_term + 2800.0 * err_soc + 400.0 * self._int_1

            err_vfa = 0.85 - vfa
            self._int_2 = float(np.clip(self._int_2 + err_vfa * self.dt, -1.0, 1.0))
            q_ad = 205.0 + 75.0 * err_vfa + 25.0 * self._int_2 + 250.0 * (p_mean - 0.10) - 90.0 * max(0.0, soc - 0.72)
            if pH < 6.95:
                q_ad -= 120.0 * (6.95 - pH)
            u = np.array([q_ad, q_chp], dtype=np.float64)

        elif self.scenario == "CoDigestionAmmonia-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, vfa, tan, nh3_est, q_A_prev, q_B_prev, cod_in]
            pH, vfa, nh3 = float(obs[3]), float(obs[4]), float(obs[6])
            err_nh3 = (0.0048 - nh3) / 0.0020
            self._int_1 = float(np.clip(self._int_1 + err_nh3 * self.dt, -2.0, 2.0))
            q_a = 80.0 + 48.0 * err_nh3 + 18.0 * self._int_1
            if pH < 7.05 and nh3 < 0.0052:
                q_a += 40.0 * (7.05 - pH)

            err_vfa = 0.80 - vfa
            self._int_2 = float(np.clip(self._int_2 + err_vfa * self.dt, -1.5, 1.5))
            q_b = 95.0 + 60.0 * err_vfa + 22.0 * self._int_2 - 110.0 * max(0.0, 7.05 - pH)
            u = np.array([q_a, q_b], dtype=np.float64)

        elif self.scenario == "DelayedVFA-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, dq_gas, dpH, lab_vfa, age_days, q_prev, alk_prev]
            y_ch4, pH, dq_gas, dpH, lab_vfa, age = (
                float(obs[1]),
                float(obs[3]),
                float(obs[4]),
                float(obs[5]),
                float(obs[6]),
                float(obs[7]),
            )
            vfa_est = lab_vfa + 0.15 * max(0.0, 7.25 - pH) * (1.0 + age) + 0.35 * max(0.0, -dpH)
            err_vfa = 0.60 - vfa_est
            self._int_1 = float(np.clip(self._int_1 + err_vfa * self.dt, -1.5, 1.5))
            q_cmd = 180.0 + 85.0 * err_vfa + 30.0 * self._int_1
            if pH < 7.10:
                q_cmd -= 150.0 * (7.10 - pH)
            if y_ch4 < 0.59:
                q_cmd -= 450.0 * (0.59 - y_ch4)
            if dq_gas > 1000.0:
                q_cmd -= 0.025 * (dq_gas - 1000.0)

            err_ph = max(0.0, 7.12 - pH) + 0.25 * max(0.0, -dpH) + 0.20 * max(0.0, lab_vfa - 0.85)
            self._int_2 = float(np.clip(self._int_2 + (err_ph - 0.06) * self.dt, 0.0, 0.5))
            alk_cmd = 0.06 * err_ph + 0.03 * self._int_2
            u = np.array([q_cmd, alk_cmd], dtype=np.float64)

        else:
            raise ValueError(f"Unknown scenario: {self.scenario!r}")

        return spec.physical_to_action(np.clip(u, spec.u_low_array(), spec.u_high_array()))
