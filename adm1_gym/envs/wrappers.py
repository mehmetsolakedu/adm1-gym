"""Observation-only safety shield wrapper for explicit Safe-RL auditing.

Projects proposed continuous policy actions smoothly into a conservative physical
envelope using ONLY the environment's realistic noisy observation `obs` (zero oracle
leakage). Separately records raw policy proposals, shielded executed actions, and
exact step-level intervention rates.
"""

from __future__ import annotations

from typing import Any
import gymnasium as gym
import numpy as np

from adm1_gym.envs.base import BaseADM1Env


class SafetyShieldWrapper(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Explicit observation-based safety projection filter with full intervention telemetry."""

    def __init__(self, env: BaseADM1Env, intervention_eps: float = 1.0e-3) -> None:
        gym.utils.RecordConstructorArgs.__init__(self, intervention_eps=intervention_eps)
        gym.Wrapper.__init__(self, env)
        self._last_obs: np.ndarray | None = None
        self._ph_ewma: float = 7.46
        self._ph_ewma_prev: float = 7.46
        self.intervention_eps = float(intervention_eps)
        self.total_steps: int = 0
        self.total_interventions: int = 0
        self.episode_steps: int = 0
        self.episode_interventions: int = 0

    @property
    def intervention_rate(self) -> float:
        return self.total_interventions / self.total_steps if self.total_steps > 0 else 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs.copy()
        self.episode_steps = 0
        self.episode_interventions = 0
        # Initialize causal EWMA pH filter from initial noisy pH observation
        base: BaseADM1Env = self.env.unwrapped  # type: ignore[assignment]
        ph_idx = 2 if base.scenario_name == "FlexBiogas-v0" else 3
        self._ph_ewma = float(obs[ph_idx])
        self._ph_ewma_prev = float(obs[ph_idx])
        return obs, info

    def _project_physical(self, u_raw: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Compute smooth, continuous safe physical projection strictly from noisy `obs`."""
        base: BaseADM1Env = self.env.unwrapped  # type: ignore[assignment]
        name = base.scenario_name
        u = u_raw.copy()

        if name == "OLRShock-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, vfa, alk, q_prev, alk_prev, cod_in]
            pH, vfa, alk, cod_in = float(obs[3]), float(obs[4]), float(obs[5]), float(obs[8])
            severity = max(
                (vfa - 0.90) / 0.55,
                (6.98 - pH) / 0.35,
                (cod_in - 95.0) / 85.0,
            )
            severity = float(np.clip(severity, 0.0, 1.0))
            if severity > 0.0:
                # Continuous cap from u_high[0]=280 down to 70 m3/d (zero threshold cliff)
                q_cap = float(base.u_high[0]) - (float(base.u_high[0]) - 70.0) * severity
                alk_floor = 0.032 * severity
                u[0] = min(u[0], q_cap)
                u[1] = max(u[1], alk_floor)
            if alk < 0.085:
                alk_sev = float(np.clip((0.085 - alk) / 0.04, 0.0, 1.0))
                u[1] = max(u[1], 0.028 * alk_sev)

        elif name == "FlexBiogas-v0":
            # obs: [q_gas, y_ch4, pH, vfa, soc, p0..p4, q_ad_prev, q_chp_prev]
            q_gas, y_ch4, pH, vfa, soc = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
            bio_sev = float(np.clip(max((vfa - 0.95) / 0.50, (6.95 - pH) / 0.35), 0.0, 1.0))
            if bio_sev > 0.0:
                q_cap = float(base.u_high[0]) - (float(base.u_high[0]) - 90.0) * bio_sev
                u[0] = min(u[0], q_cap)

            cap = float(getattr(base, "GAS_STORE_CAP_NM3", 2400.0))
            est_ch4_prod = q_gas * np.clip(y_ch4, 0.45, 0.78)
            if soc < 0.22:
                # Allow negative delta when soc < 0.14 so CHP actively throttles below production to recharge
                max_safe_draw = est_ch4_prod + (soc - 0.14) * cap / base.dt
                u[1] = min(u[1], max(float(base.u_low[1]), max_safe_draw))
            elif soc > 0.78:
                min_safe_draw = est_ch4_prod + (soc - 0.84) * cap / base.dt
                u[1] = max(u[1], min(float(base.u_high[1]), min_safe_draw))
                soc_sev = float(np.clip((soc - 0.78) / 0.12, 0.0, 1.0))
                u[0] = min(u[0], float(base.u_high[0]) - (float(base.u_high[0]) - 130.0) * soc_sev)

        elif name == "CoDigestionAmmonia-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, vfa, tan, nh3_est, q_A_prev, q_B_prev, cod_in]
            pH, vfa, nh3 = float(obs[3]), float(obs[4]), float(obs[6])
            sev_n = float(np.clip((nh3 - 0.0050) / 0.0014, 0.0, 1.0))
            if sev_n > 0.0:
                u[0] = min(u[0], float(base.u_high[0]) - (float(base.u_high[0]) - 25.0) * sev_n)

            sev_a = float(np.clip(max((vfa - 0.95) / 0.50, (7.02 - pH) / 0.30), 0.0, 1.0))
            if sev_a > 0.0:
                u[1] = min(u[1], float(base.u_high[1]) - (float(base.u_high[1]) - 30.0) * sev_a)
                if pH < 6.95 and nh3 < 0.0050:
                    ph_sev = float(np.clip((6.95 - pH) / 0.25, 0.0, 1.0))
                    u[0] = max(u[0], 20.0 + 45.0 * ph_sev)

            # Smooth combined loading cap when VFA climbs above 0.90
            if vfa > 0.90:
                tot_sev = float(np.clip((vfa - 0.90) / 0.55, 0.0, 1.0))
                tot_cap = 320.0 - 150.0 * tot_sev
                if (u[0] + u[1]) > tot_cap:
                    scale = tot_cap / max(u[0] + u[1], 1.0e-9)
                    u[0] *= scale
                    u[1] *= scale

        elif name == "DelayedVFA-v0":
            # obs: [q_gas, y_ch4, y_co2, pH, dq_gas, dpH, lab_vfa, age_days, q_prev, alk_prev]
            y_ch4, dq_gas, lab_vfa, age = float(obs[1]), float(obs[4]), float(obs[6]), float(obs[7])
            # Use causal EWMA-filtered pH & rate of change to eliminate 1-step white sensor noise false triggers
            ph_filt = self._ph_ewma
            dph_filt = (self._ph_ewma - self._ph_ewma_prev) / base.dt
            warn_ph = max(0.0, (7.12 - ph_filt) / 0.45) + max(0.0, (-dph_filt - 0.16) / 0.45)
            warn_vfa = max(0.0, (lab_vfa - 0.85) / 0.60) * (1.0 + 0.12 * min(age, 3.0))
            warn_gas = max(0.0, (0.59 - y_ch4) / 0.08) + max(0.0, (dq_gas - 1400.0) / 3000.0)
            sev = float(np.clip(max(warn_ph, warn_vfa, 0.7 * warn_gas), 0.0, 1.0))
            if sev > 0.0:
                q_cap = float(base.u_high[0]) - (float(base.u_high[0]) - 70.0) * sev
                alk_floor = 0.034 * sev
                u[0] = min(u[0], q_cap)
                u[1] = max(u[1], alk_floor)
        else:
            raise ValueError(f"SafetyShieldWrapper does not support unknown scenario: {name!r}")

        return np.clip(u, base.u_low, base.u_high)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._last_obs is not None, "Call reset() before step()"
        base: BaseADM1Env = self.env.unwrapped  # type: ignore[assignment]
        raw_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        u_raw = base.action_to_physical(raw_action)
        u_safe = self._project_physical(u_raw, self._last_obs)
        safe_action = base.physical_to_action(u_safe)

        shift_l2 = float(np.linalg.norm(safe_action - raw_action))
        intervened = shift_l2 > self.intervention_eps
        self.total_steps += 1
        self.episode_steps += 1
        if intervened:
            self.total_interventions += 1
            self.episode_interventions += 1

        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        self._last_obs = obs.copy()
        ph_idx = 2 if base.scenario_name == "FlexBiogas-v0" else 3
        self._ph_ewma_prev = self._ph_ewma
        self._ph_ewma = 0.35 * float(obs[ph_idx]) + 0.65 * self._ph_ewma

        # Preserve true pre-shield policy action in info["raw_action"] (SPEC.md contract)
        info["raw_action"] = raw_action.copy()
        info["raw_policy_action"] = raw_action.copy()
        info["shielded_action"] = safe_action.copy()
        info["shield_intervened"] = bool(intervened)
        info["shield_shift_l2"] = shift_l2
        return obs, reward, terminated, truncated, info
