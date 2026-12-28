"""Model Predictive Controllers for ADM1-Gym:

1. RealisticMPCController ("MPC"):
   - Strictly matched observations (`obs` + immutable `PlantPublicSpec` ONLY; rejects `Env`).
   - Uses an online-calibrated reduced-order nonlinear anaerobic digestion surrogate
     (3 propagated dynamic process states plus algebraic pH, and algebraic NH3 in
     `CoDigestionAmmonia-v0`, alongside previous-actuator memory) solved in ramp-bounded
     normalized action space via L-BFGS-B.
   - `v0.2.0` (`P02` fix): activates the online-adapted `_ch4_yield_hat` estimator in
     `CoDigestionAmmonia-v0` (configurable via `use_yield_adaptation=True|False` for ablation).
   - `v0.3.0` fix: anchors predicted surrogate `pH` in `CoDigestionAmmonia-v0` to measured
     `obs[3]` via a clipped horizon bias (`anchor_ph=True` by default; `anchor_ph=False`
     reproduces `v0.2.0` behavior for ablation).

2. NMPCOracleController ("NMPC-Oracle"):
   - Explicitly labeled **privileged finite-horizon NMPC reference** (not an absolute
     global upper bound and never directly comparable to observation-only controllers).
   - Accesses true noise-free 35-state ADM1 vector, exact BSM2-ADM1 ODE dynamics, and
     exact disturbance preview strictly via `act_privileged(obs, env)`.
   - `v0.2.0` (`P03` fix): clips effective horizon to `min(H, N - step0)`, prevents
     terminal gasholder inventory double-counting for `step0 >= N - H`, uses
     `max_solver_steps=2000`, generalizes move-block structure to arbitrary `H`
     (including `H=4` and `H=12`), and supports `optimizer in {"block_coord", "lbfgsb"}`.
"""

from __future__ import annotations

from typing import Any, Literal
import numpy as np
from scipy.optimize import minimize

from adm1_gym.controllers.pi import BaseController
from adm1_gym.envs.base import BaseADM1Env, CH4_KWH_ELEC_PER_NM3
from adm1_gym.envs.public_spec import PlantPublicSpec
from adm1_gym.model import compute_observables
from adm1_gym.model.fast_ode import integrate_sdirk4_vec


class RealisticMPCController(BaseController):
    """Matched-observation nonlinear MPC using an online-adapted reduced control model."""

    name = "MPC"
    is_privileged = False

    def __init__(
        self,
        scenario: str,
        horizon: int = 6,
        dt: float = 0.25,
        use_yield_adaptation: bool = True,
        anchor_ph: bool = True,
    ) -> None:
        self.scenario = scenario.removeprefix("ADM1-")
        if horizon < 1 or horizon > 12:
            raise ValueError(f"horizon must be in [1, 12], got {horizon}")
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.use_yield_adaptation = bool(use_yield_adaptation)
        self.anchor_ph = bool(anchor_ph)
        self._vfa_hat: float = 0.24
        self._ch4_yield_hat: float = 11.5
        self._alk_hat: float = 0.14
        self._a_plan: np.ndarray | None = None

    def reset(self) -> None:
        self._vfa_hat = 0.24
        self._ch4_yield_hat = 11.5
        self._alk_hat = 0.14
        self._a_plan = None

    def _u_prev_from_obs(self, obs: np.ndarray) -> np.ndarray:
        """Extract previous executed actuator state strictly from `obs`."""
        if self.scenario == "OLRShock-v0":
            return np.array([float(obs[6]), float(obs[7])], dtype=np.float64)
        if self.scenario == "FlexBiogas-v0":
            return np.array([float(obs[10]), float(obs[11])], dtype=np.float64)
        if self.scenario == "CoDigestionAmmonia-v0":
            return np.array([float(obs[7]), float(obs[8])], dtype=np.float64)
        if self.scenario == "DelayedVFA-v0":
            return np.array([float(obs[8]), float(obs[9])], dtype=np.float64)
        raise ValueError(f"Unknown scenario: {self.scenario!r}")

    def _update_estimator(self, obs: np.ndarray) -> None:
        """Causal recursive measurement update strictly from noisy `obs`."""
        q_gas = float(obs[0])
        y_ch4 = float(np.clip(obs[1], 0.35, 0.80))
        ch4_now = q_gas * y_ch4

        if self.scenario == "OLRShock-v0":
            vfa_m, alk_m, q_prev = float(obs[4]), float(obs[5]), max(float(obs[6]), 40.0)
            self._vfa_hat = 0.70 * vfa_m + 0.30 * self._vfa_hat
            self._alk_hat = 0.70 * alk_m + 0.30 * self._alk_hat
            self._ch4_yield_hat = 0.80 * self._ch4_yield_hat + 0.20 * np.clip(ch4_now / q_prev, 4.0, 35.0)
        elif self.scenario == "FlexBiogas-v0":
            vfa_m, q_prev = float(obs[3]), max(float(obs[10]), 40.0)
            self._vfa_hat = 0.70 * vfa_m + 0.30 * self._vfa_hat
            self._ch4_yield_hat = 0.80 * self._ch4_yield_hat + 0.20 * np.clip(ch4_now / q_prev, 5.0, 28.0)
        elif self.scenario == "CoDigestionAmmonia-v0":
            vfa_m = float(obs[4])
            q_tot = max(float(obs[7]) + float(obs[8]), 40.0)
            self._vfa_hat = 0.70 * vfa_m + 0.30 * self._vfa_hat
            self._ch4_yield_hat = 0.80 * self._ch4_yield_hat + 0.20 * np.clip(ch4_now / q_tot, 5.0, 30.0)
        elif self.scenario == "DelayedVFA-v0":
            pH, dpH, lab_vfa, age, q_prev = (
                float(obs[3]),
                float(obs[5]),
                float(obs[6]),
                float(obs[7]),
                max(float(obs[8]), 40.0),
            )
            soft_vfa = lab_vfa + 0.65 * max(0.0, 7.24 - pH) * (1.0 + 0.55 * age) + 0.50 * max(0.0, -dpH)
            self._vfa_hat = 0.60 * soft_vfa + 0.40 * self._vfa_hat
            self._ch4_yield_hat = 0.80 * self._ch4_yield_hat + 0.20 * np.clip(ch4_now / q_prev, 4.0, 35.0)

    def _rollout_cost(self, a_seq: np.ndarray, obs: np.ndarray, spec: PlantPublicSpec) -> float:
        """Evaluate H-step receding-horizon objective over normalized move blocks."""
        u_prev = self._u_prev_from_obs(obs)
        u_low = spec.u_low_array()
        u_high = spec.u_high_array()
        u_max_ramp = spec.u_max_ramp_array()
        dt = self.dt
        V_liq = spec.v_liq
        ch4_kwh = spec.ch4_kwh_elec_per_nm3
        n_blocks = a_seq.shape[0]
        cost = 0.0

        if self.scenario in ("OLRShock-v0", "DelayedVFA-v0"):
            pH = float(obs[3])
            vfa = float(self._vfa_hat)
            alk = float(obs[5]) if self.scenario == "OLRShock-v0" else max(0.05, 0.14 - 0.14 * max(0.0, 7.35 - pH))
            if self.scenario == "OLRShock-v0":
                cod_in = float(obs[8])
            else:
                y_ch4 = float(obs[1])
                cod_in = (
                    57.0
                    + 48.0 * max(0.0, 7.22 - pH)
                    + 28.0 * max(0.0, vfa - 0.45)
                    + 180.0 * max(0.0, 0.61 - y_ch4)
                )
            ch4_rate = float(obs[0] * np.clip(obs[1], 0.4, 0.78))
            price = 0.11

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k // 2)
                u_tgt = spec.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -u_max_ramp, u_max_ramp), u_low, u_high)
                q_ad, alk_dose = float(u[0]), float(u[1])
                D = q_ad / V_liq

                acid_in = D * max(cod_in - 26.0, 8.0) * 0.45
                i_ph = 1.0 / (1.0 + 10.0 ** (3.0 * (6.5 - pH)))
                meth_rate = 1.45 * (vfa / (0.28 + vfa)) * i_ph
                vfa = max(0.05, vfa + dt * (acid_in - meth_rate - D * vfa))
                alk = np.clip(
                    alk + dt * (D * (0.028 + alk_dose - alk) - 0.018 * max(0.0, vfa - 0.35)),
                    0.015,
                    0.25,
                )
                pH = float(np.clip(7.45 + 1.15 * np.log10(max(alk, 0.015) / 0.14) - 0.40 * max(0.0, vfa - 0.35), 4.5, 8.2))
                ch4_target = max(250.0, q_ad * self._ch4_yield_hat * (cod_in / 57.0) ** 0.50 * i_ph)
                ch4_rate = ch4_rate + (dt / 0.80) * (ch4_target - ch4_rate)

                rev = ch4_rate * dt * ch4_kwh * price
                opex = (0.25 * q_ad + 120.0 * q_ad * alk_dose + 0.85 * max(0.0, 170.0 - q_ad)) * dt
                pen = (
                    600.0 * max(0.0, 6.85 - pH) ** 2
                    + 260.0 * max(0.0, 6.85 - pH)
                    + 260.0 * max(0.0, vfa - 1.10)
                    + 120.0 * max(0.0, vfa - 0.85) ** 2
                    + 0.4 * float(np.sum((a_seq[b_idx] - spec.physical_to_action(u_prev)) ** 2))
                )
                cost -= (rev - opex - pen) / 100.0
                u_prev = u

        elif self.scenario == "FlexBiogas-v0":
            q_gas, y_ch4, pH, vfa, soc = float(obs[0]), float(obs[1]), float(obs[2]), float(self._vfa_hat), float(obs[4])
            ch4_rate = q_gas * np.clip(y_ch4, 0.45, 0.78)
            prices_obs = obs[5:10]
            p_avg = float(np.mean(prices_obs))
            cap = spec.gas_store_cap_nm3

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k)
                u_tgt = spec.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -u_max_ramp, u_max_ramp), u_low, u_high)
                q_ad, q_chp = float(u[0]), float(u[1])
                D = q_ad / V_liq
                p_k = float(prices_obs[k]) if k < 5 else float(prices_obs[k % 4])

                vfa = max(0.05, vfa + dt * (D * 14.0 - 1.50 * (vfa / (0.25 + vfa)) - D * vfa))
                pH = float(np.clip(7.45 - 0.25 * max(0.0, vfa - 0.30), 5.0, 8.2))
                ch4_tgt = max(400.0, q_ad * self._ch4_yield_hat)
                ch4_rate = ch4_rate + (dt / 0.75) * (ch4_tgt - ch4_rate)

                ch4_avail = soc * cap + ch4_rate * dt
                ch4_disp = min(q_chp * dt, max(0.0, ch4_avail))
                ch4_after = ch4_avail - ch4_disp
                flared = max(0.0, ch4_after - cap)
                soc = float(np.clip(ch4_after / cap, 0.0, 1.0))

                rev = ch4_disp * ch4_kwh * p_k
                opex = 0.72 * q_ad * dt + 0.015 * ch4_disp * ch4_kwh + 0.25 * flared
                pen = (
                    1600.0 * (max(0.0, 0.18 - soc) + max(0.0, soc - 0.82))
                    + 6000.0 * (max(0.0, 0.15 - soc) ** 2 + max(0.0, soc - 0.85) ** 2)
                    + 220.0 * max(0.0, vfa - 1.15)
                    + 400.0 * max(0.0, 6.80 - pH)
                )
                cost -= (rev - opex - pen) / 100.0
                u_prev = u
            soc_valued = min(soc, 0.80)
            cost -= (soc_valued * cap * ch4_kwh * max(p_avg, 0.03) * 0.90) / 100.0

        elif self.scenario == "CoDigestionAmmonia-v0":
            pH = float(obs[3])
            vfa = float(self._vfa_hat)
            tan = float(obs[5])
            ch4_rate = float(obs[0] * np.clip(obs[1], 0.4, 0.78))
            price = 0.11
            ka_in = spec.k_a_in

            # P02 fix: couple online-adapted _ch4_yield_hat causally into the CoDigestion surrogate
            q_a_obs, q_b_obs = float(obs[7]), float(obs[8])
            nom_yield_obs = (13.0 * q_a_obs + 24.0 * q_b_obs) / max(q_a_obs + q_b_obs, 1.0)
            yield_scale = (
                float(np.clip(self._ch4_yield_hat / max(nom_yield_obs, 1.0), 0.4, 2.0))
                if self.use_yield_adaptation
                else 1.0
            )

            # v0.3.0 fix: anchor surrogate pH to measured obs[3] at k=0 to prevent bias-induced acidification
            frac_a_obs = q_a_obs / max(q_a_obs + q_b_obs, 1.0)
            pH_model_0 = 7.40 + 0.45 * (frac_a_obs - 0.45) - 0.35 * max(0.0, vfa - 0.40)
            pH_bias = float(np.clip(pH - pH_model_0, -1.5, 1.5)) if self.anchor_ph else 0.0

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k // 2)
                u_tgt = spec.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -u_max_ramp, u_max_ramp), u_low, u_high)
                q_a, q_b = float(u[0]), float(u[1])
                q_tot = q_a + q_b
                D = q_tot / V_liq
                frac_a = q_a / max(q_tot, 1.0)
                frac_b = 1.0 - frac_a

                tan_in_eff = 0.38 * frac_a + 0.025 * frac_b
                tan = max(0.01, tan + dt * D * (tan_in_eff - tan))
                pH = float(np.clip(7.40 + 0.45 * (frac_a - 0.45) - 0.35 * max(0.0, vfa - 0.40) + pH_bias, 4.8, 8.2))
                sh = 10.0 ** (-pH)
                nh3 = tan * ka_in / (ka_in + sh)

                i_nh3 = 1.0 / (1.0 + nh3 / 0.0018)
                i_ph = 1.0 / (1.0 + 10.0 ** (3.0 * (6.5 - pH)))
                acid_load = D * (32.0 * frac_a + 68.0 * frac_b)
                meth_cap = 1.95 * (vfa / (0.25 + vfa)) * (i_nh3 / 0.305) * i_ph
                vfa = max(0.05, vfa + dt * (acid_load - meth_cap - D * vfa))

                ch4_tgt = max(
                    300.0,
                    (13.0 * q_a + 24.0 * q_b) * yield_scale * min(1.3, (i_nh3 / 0.305) ** 0.55) * i_ph,
                )
                ch4_rate = ch4_rate + (dt / 0.90) * (ch4_tgt - ch4_rate)

                rev = ch4_rate * dt * ch4_kwh * price
                opex = (0.35 * q_a + 0.95 * q_b) * dt
                pen = (
                    600.0 * max(0.0, 6.90 - pH)
                    + 260.0 * max(0.0, vfa - 1.15)
                    + 120.0 * max(0.0, vfa - 0.90) ** 2
                    + 120000.0 * max(0.0, nh3 - 0.0055)
                )
                cost -= (rev - opex - pen) / 100.0
                u_prev = u

        return float(cost)

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        if not isinstance(spec, PlantPublicSpec):
            raise TypeError(
                f"RealisticMPCController requires immutable PlantPublicSpec (got {type(spec).__name__}); "
                "passing Env or info instances to realistic controllers is forbidden."
            )
        self._update_estimator(obs)

        n_blocks = 4 if self.scenario == "FlexBiogas-v0" else 3
        u_prev = self._u_prev_from_obs(obs)
        a_prev = spec.physical_to_action(u_prev).astype(np.float64)
        u_low = spec.u_low_array()
        u_high = spec.u_high_array()
        u_max_ramp = spec.u_max_ramp_array()

        u0_lo = np.maximum(u_low, u_prev - u_max_ramp)
        u0_hi = np.minimum(u_high, u_prev + u_max_ramp)
        a0_lo = spec.physical_to_action(u0_lo).astype(np.float64)
        a0_hi = spec.physical_to_action(u0_hi).astype(np.float64)

        bounds: list[tuple[float, float]] = [(float(a0_lo[0]), float(a0_hi[0])), (float(a0_lo[1]), float(a0_hi[1]))]
        bounds.extend([(-1.0, 1.0)] * (2 * (n_blocks - 1)))

        if self.scenario == "FlexBiogas-v0":
            ch4_now = float(obs[0] * np.clip(obs[1], 0.45, 0.78))
            soc_now = float(obs[4])
            p4 = obs[5:9]
            p_mean = float(np.mean(obs[5:10]))
            q_chp_init = np.clip(
                ch4_now + 3000.0 * (soc_now - 0.50) + 1600.0 * np.tanh((p4 - p_mean) / 0.045),
                u_low[1],
                u_high[1],
            )
            q_ad_init = np.full(4, 220.0 if soc_now < 0.72 else 140.0)
            x0_safe = np.concatenate(
                [spec.physical_to_action(np.array([q_ad_init[i], q_chp_init[i]])) for i in range(4)]
            ).astype(np.float64)
            if self._a_plan is not None and len(self._a_plan) == n_blocks * 2:
                x0_prev = np.concatenate([self._a_plan[2:], self._a_plan[-2:]])
                c_prev = self._rollout_cost(x0_prev.reshape(n_blocks, 2), obs, spec)
                c_safe = self._rollout_cost(x0_safe.reshape(n_blocks, 2), obs, spec)
                x0 = x0_prev if c_prev <= c_safe else x0_safe
            else:
                x0 = x0_safe
        elif self._a_plan is None or len(self._a_plan) != n_blocks * 2:
            x0 = np.tile(a_prev, n_blocks)
        else:
            x0 = np.concatenate([self._a_plan[2:], self._a_plan[-2:]])

        x0[0] = np.clip(x0[0], a0_lo[0], a0_hi[0])
        x0[1] = np.clip(x0[1], a0_lo[1], a0_hi[1])

        res = minimize(
            lambda x: self._rollout_cost(x.reshape(n_blocks, 2), obs, spec),
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 28, "ftol": 1e-4},
        )
        self._a_plan = np.clip(res.x, -1.0, 1.0)
        return self._a_plan[:2].astype(np.float32)


class NMPCOracleController(BaseController):
    """Explicitly labeled privileged finite-horizon NMPC reference.

    Accesses true noise-free 35-state ADM1 vector, exact BSM2-ADM1 ODE solver,
    and exact future disturbance realizations over horizon H steps strictly through
    `act_privileged(obs, env)`. Not directly comparable to observation-only controllers.
    """

    name = "NMPC-Oracle"
    is_privileged = True

    def __init__(
        self,
        scenario: str,
        horizon: int = 4,
        dt: float = 0.25,
        optimizer: Literal["block_coord", "lbfgsb"] = "block_coord",
        fix_terminal_horizon: bool = True,
        max_solver_steps: int = 2000,
    ) -> None:
        self.scenario = scenario.removeprefix("ADM1-")
        if int(horizon) < 1 or int(horizon) > 16:
            raise ValueError(f"horizon must be in [1, 16], got {horizon}")
        if optimizer not in ("block_coord", "lbfgsb"):
            raise ValueError(f"optimizer must be 'block_coord' or 'lbfgsb', got {optimizer!r}")
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.optimizer: Literal["block_coord", "lbfgsb"] = optimizer
        self.fix_terminal_horizon = bool(fix_terminal_horizon)
        self.max_solver_steps = int(max_solver_steps)
        self._best_blocks: np.ndarray | None = None

    def reset(self) -> None:
        self._best_blocks = None

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        raise TypeError(
            "NMPCOracleController is a privileged finite-horizon NMPC reference; "
            "invoke act_privileged(obs, env) via evaluate_privileged_controller instead of act()."
        )

    def _effective_horizon(self, base: BaseADM1Env) -> int:
        if not self.fix_terminal_horizon:
            return self.horizon
        rem = max(1, int(base.n_steps) - int(base._step_idx))
        return min(self.horizon, rem)

    def _n_blocks_for_horizon(self, h_eff: int) -> int:
        if self.scenario == "FlexBiogas-v0":
            return h_eff
        return max(1, (h_eff + 1) // 2)

    def _simulate_horizon(self, u_blocks: np.ndarray, base: BaseADM1Env) -> float:
        """Exact nonlinear BSM2-ADM1 rollout over effective horizon using true state & disturbances."""
        assert base._disturbances is not None
        y = base._state.copy()
        u_prev = base._u_prev.copy()
        step0 = int(base._step_idx)
        h_eff = self._effective_horizon(base)
        soc = float(getattr(base, "_gas_soc", 0.50))
        cap = float(getattr(base, "GAS_STORE_CAP_NM3", 2400.0))
        p_arr = base.solver.params_arr
        is_flex = self.scenario == "FlexBiogas-v0"
        total_obj = 0.0
        n_b = u_blocks.shape[0]

        for h in range(h_eff):
            k = step0 + h
            u_tgt = u_blocks[min(h, n_b - 1)] if is_flex else u_blocks[min(h // 2, n_b - 1)]
            u = np.clip(u_prev + np.clip(u_tgt - u_prev, -base.u_max_ramp, base.u_max_ramp), base.u_low, base.u_high)
            q_in, inf = base._build_influent_and_flow(u, k)

            y_nxt, status, _, _ = integrate_sdirk4_vec(
                y,
                self.dt,
                q_in,
                inf,
                p_arr,
                base.solver.rtol,
                base.solver.atol_vec,
                self.max_solver_steps,
                0.0,
            )
            if status != 0 or not np.all(np.isfinite(y_nxt)):
                return 1.0e5
            y = np.maximum(y_nxt, 0.0)
            obs_p = compute_observables(y, base.params)

            extra: dict[str, float] = {}
            if is_flex:
                ch4_avail = soc * cap + obs_p["q_ch4_stp"] * self.dt
                ch4_disp = min(float(u[1]) * self.dt, max(0.0, ch4_avail))
                ch4_after = ch4_avail - ch4_disp
                flared = max(0.0, ch4_after - cap)
                soc = float(np.clip(ch4_after / cap, 0.0, 1.0))
                extra = {
                    "gas_soc": soc,
                    "ch4_dispatched_nm3": float(ch4_disp),
                    "flared_nm3": float(flared),
                    "shortfall_nm3": 0.0,
                }
            elif self.scenario == "DelayedVFA-v0":
                extra = {"lab_vfa": obs_p["vfa_tot"], "lab_vfa_age_days": 0.0}

            _, eval_info = base._evaluate_step(u, obs_p, extra, k)
            econ_step = float(eval_info["net_profit_eur"]) / 100.0
            vfa = obs_p["vfa_tot"]
            pH = obs_p["pH"]
            nh3 = obs_p["S_nh3"]

            hard_pen = (
                40.0 * max(0.0, vfa - 1.40)
                + 200.0 * max(0.0, vfa - 1.50)
                + 200.0 * max(0.0, 6.62 - pH)
                + 200.0 * max(0.0, pH - 7.98)
            )
            if self.scenario == "CoDigestionAmmonia-v0":
                hard_pen += 45000.0 * max(0.0, nh3 - 0.0063) + 200.0 * max(0.0, 6.72 - pH)
            if is_flex:
                hard_pen += 160.0 * (max(0.0, 0.12 - soc) + max(0.0, soc - 0.88))
            if pH < 4.5:
                hard_pen += 500.0

            total_obj += econ_step - hard_pen
            u_prev = u

        # P03 fix: add continuation gasholder valuation ONLY when the episode end (n_steps - 1)
        # has NOT already settled terminal_soc_eur inside _evaluate_step!
        if is_flex and ((not self.fix_terminal_horizon) or (step0 + h_eff < base.n_steps)):
            total_obj += (min(soc, 0.88) * cap * CH4_KWH_ELEC_PER_NM3 * 0.11) / 100.0

        return float(-total_obj)

    def _warm_start_candidates(self, base: BaseADM1Env, h_eff: int) -> list[np.ndarray]:
        lo, hi = base.u_low, base.u_high
        n_blocks = self._n_blocks_for_horizon(h_eff)
        if self.scenario == "FlexBiogas-v0":
            assert base._disturbances is not None
            k0 = int(base._step_idx)
            p_h = base._disturbances.price_seq[k0 : k0 + h_eff]
            p_mean = float(np.mean(p_h))
            ch4_now = float(base._obs_phys.get("q_ch4_stp", 2350.0))
            soc_now = float(getattr(base, "_gas_soc", 0.50))
            soc_fb = 3000.0 * (soc_now - 0.50)
            chp_arb = np.clip(ch4_now + soc_fb + 2400.0 * np.tanh((p_h - p_mean) / 0.030), lo[1], hi[1])
            cands = [
                np.column_stack([np.full(h_eff, 260.0), chp_arb]),
                np.column_stack([np.full(h_eff, 260.0), np.clip(chp_arb + 700.0, lo[1], hi[1])]),
                np.column_stack([np.full(h_eff, 260.0), np.clip(chp_arb - 700.0, lo[1], hi[1])]),
                np.column_stack([np.full(h_eff, 200.0), chp_arb]),
            ]
            if self._best_blocks is not None and self._best_blocks.shape[0] >= 1:
                if self._best_blocks.shape[0] >= h_eff + 1:
                    shifted = self._best_blocks[1 : 1 + h_eff].copy()
                elif self._best_blocks.shape[0] >= 2:
                    tail = np.repeat(self._best_blocks[-1:], max(0, h_eff - (self._best_blocks.shape[0] - 1)), axis=0)
                    shifted = np.vstack([self._best_blocks[1:], tail])[:h_eff]
                else:
                    shifted = np.repeat(self._best_blocks[-1:], h_eff, axis=0)
                cands.insert(0, shifted)
            return cands

        def _const(vec: Any) -> np.ndarray:
            return np.tile(np.asarray(vec, dtype=np.float64), (n_blocks, 1))

        cands = [
            _const(base._u_prev),
            _const([hi[0], lo[1]]),
            _const([lo[0], hi[1]]),
        ]
        if self.scenario == "CoDigestionAmmonia-v0":
            cands.extend([
                _const([115.0, 145.0]),
                _const([75.0, 155.0]),
                _const([135.0, 95.0]),
            ])
        if self._best_blocks is not None and self._best_blocks.shape[0] >= 1:
            prev_n = self._best_blocks.shape[0]
            if prev_n == n_blocks:
                cands.insert(0, self._best_blocks.copy())
                if prev_n >= 2:
                    cands.insert(0, np.vstack([self._best_blocks[1:], self._best_blocks[-1:]]))
            elif prev_n > n_blocks:
                cands.insert(0, self._best_blocks[-n_blocks:].copy())
            else:
                pad = np.repeat(self._best_blocks[-1:], n_blocks - prev_n, axis=0)
                cands.insert(0, np.vstack([self._best_blocks, pad]))
        return cands

    def _optimize_lbfgsb(self, cur: np.ndarray, best_cost: float, base: BaseADM1Env) -> tuple[np.ndarray, float]:
        """Optimize decision blocks with box-bounded L-BFGS-B in normalized [-1, 1] coordinates."""
        is_flex = self.scenario == "FlexBiogas-v0"
        n_blocks = cur.shape[0]
        lo = base.u_low
        hi = base.u_high
        span = np.maximum(hi - lo, 1.0e-12)
        u0_lo = np.maximum(lo, base._u_prev - base.u_max_ramp)
        u0_hi = np.minimum(hi, base._u_prev + base.u_max_ramp)

        if is_flex:
            feed_starts = list(range(0, n_blocks, 2))
            n_feed = len(feed_starts)

            def _pack(u_mat: np.ndarray) -> np.ndarray:
                f_vals = np.array([2.0 * (u_mat[b, 0] - lo[0]) / span[0] - 1.0 for b in feed_starts], dtype=np.float64)
                c_vals = 2.0 * (u_mat[:, 1] - lo[1]) / span[1] - 1.0
                return np.clip(np.concatenate([f_vals, c_vals]), -1.0, 1.0)

            def _unpack(z: np.ndarray) -> np.ndarray:
                u_mat = np.empty((n_blocks, 2), dtype=np.float64)
                for idx, b in enumerate(feed_starts):
                    u_f = lo[0] + 0.5 * (np.clip(z[idx], -1.0, 1.0) + 1.0) * span[0]
                    u_mat[b : min(b + 2, n_blocks), 0] = u_f
                u_mat[:, 1] = lo[1] + 0.5 * (np.clip(z[n_feed:], -1.0, 1.0) + 1.0) * span[1]
                return u_mat

            a0_f_lo = float(2.0 * (u0_lo[0] - lo[0]) / span[0] - 1.0)
            a0_f_hi = float(2.0 * (u0_hi[0] - lo[0]) / span[0] - 1.0)
            a0_c_lo = float(2.0 * (u0_lo[1] - lo[1]) / span[1] - 1.0)
            a0_c_hi = float(2.0 * (u0_hi[1] - lo[1]) / span[1] - 1.0)
            bounds = [(a0_f_lo, a0_f_hi)] + [(-1.0, 1.0)] * (n_feed - 1)
            bounds += [(a0_c_lo, a0_c_hi)] + [(-1.0, 1.0)] * (n_blocks - 1)
        else:
            def _pack(u_mat: np.ndarray) -> np.ndarray:
                return np.clip(2.0 * (u_mat - lo) / span - 1.0, -1.0, 1.0).reshape(-1)

            def _unpack(z: np.ndarray) -> np.ndarray:
                z_mat = np.clip(z.reshape(n_blocks, 2), -1.0, 1.0)
                return lo + 0.5 * (z_mat + 1.0) * span

            a0_lo = (2.0 * (u0_lo - lo) / span - 1.0).astype(np.float64)
            a0_hi = (2.0 * (u0_hi - lo) / span - 1.0).astype(np.float64)
            bounds = [(float(a0_lo[0]), float(a0_hi[0])), (float(a0_lo[1]), float(a0_hi[1]))]
            bounds.extend([(-1.0, 1.0)] * (2 * (n_blocks - 1)))

        z0 = _pack(cur)
        for i, (b_lo, b_hi) in enumerate(bounds):
            z0[i] = float(np.clip(z0[i], b_lo, b_hi))

        # Nominal L-BFGS-B cap (maxfun=72); realized rollouts differ from block_coord
        res = minimize(
            lambda z: self._simulate_horizon(_unpack(z), base),
            z0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 6, "maxfun": 72, "ftol": 1e-4, "eps": 2e-2},
        )
        cand = _unpack(res.x)
        cand_cost = float(self._simulate_horizon(cand, base))
        if cand_cost < best_cost:
            return cand, cand_cost
        return cur, best_cost

    def act_privileged(self, obs: np.ndarray, env: BaseADM1Env) -> np.ndarray:
        """Privileged NMPC reference step (explicitly requires raw `BaseADM1Env`)."""
        base = env.unwrapped
        is_flex = self.scenario == "FlexBiogas-v0"
        h_eff = self._effective_horizon(base)

        cands = self._warm_start_candidates(base, h_eff)
        best_cost = 1.0e18
        cur = cands[0].copy()
        for cand in cands:
            c = self._simulate_horizon(cand, base)
            if c < best_cost:
                best_cost = c
                cur = cand.copy()

        if self.optimizer == "lbfgsb":
            cur, best_cost = self._optimize_lbfgsb(cur, best_cost, base)
        else:
            # Continuous multi-scale Hooke-Jeeves / pattern search refinement over ALL blocks
            span = base.u_high - base.u_low
            n_blocks = cur.shape[0]
            for scale in (0.18, 0.06):
                for b in range(n_blocks):
                    for d in range(2):
                        # In FlexBiogas, optimize feed in 2-step blocks (0..1, 2..3, ...) and CHP per step
                        if is_flex and d == 0 and (b % 2 == 1):
                            continue
                        step_d = scale * span[d]
                        for sgn in (-1.0, 1.0):
                            trial = cur.copy()
                            if is_flex and d == 0:
                                b_end = min(b + 2, n_blocks)
                                trial[b:b_end, 0] = np.clip(
                                    trial[b:b_end, 0] + sgn * step_d, base.u_low[0], base.u_high[0]
                                )
                            else:
                                trial[b, d] = np.clip(trial[b, d] + sgn * step_d, base.u_low[d], base.u_high[d])
                            c = self._simulate_horizon(trial, base)
                            if c < best_cost:
                                best_cost = c
                                cur = trial
                                break

        self._best_blocks = cur.copy()
        return base.physical_to_action(cur[0])
