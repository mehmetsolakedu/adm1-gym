"""Model Predictive Controllers for ADM1-Gym:

1. RealisticMPCController ("MPC"):
   - Strictly matched observations (`obs` ONLY — including reading previous actuator
     positions from `obs`; zero hidden state or future disturbance access, except the
     observable 24h day-ahead electricity price forecast in FlexBiogas-v0).
   - Uses an online-calibrated 4-state nonlinear control-oriented anaerobic digestion
     surrogate solved in ramp-bounded normalized action space via L-BFGS-B.

2. NMPCOracleController ("NMPC-Oracle"):
   - Explicitly labeled finite-horizon upper-bound reference (following PC-Gym, Bloor et al., 2024).
   - Uses true noise-free 35-state ADM1 state, exact BSM2-ADM1 ODE dynamics, exact disturbance
     preview, and multi-block continuous optimization over horizon H=4 steps (24h).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from adm1_gym.controllers.pi import BaseController
from adm1_gym.envs.base import BaseADM1Env, CH4_KWH_ELEC_PER_NM3
from adm1_gym.model import compute_observables
from adm1_gym.model.fast_ode import integrate_sdirk4


class RealisticMPCController(BaseController):
    """Matched-observation nonlinear MPC using an online-adapted reduced control model."""

    name = "MPC"

    def __init__(self, scenario: str, horizon: int = 6, dt: float = 0.25) -> None:
        self.scenario = scenario.removeprefix("ADM1-")
        if horizon < 1 or horizon > 12:
            raise ValueError(f"horizon must be in [1, 12], got {horizon}")
        self.horizon = int(horizon)
        self.dt = float(dt)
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
            pH, dpH, lab_vfa, age, q_prev = float(obs[3]), float(obs[5]), float(obs[6]), float(obs[7]), max(float(obs[8]), 40.0)
            soft_vfa = lab_vfa + 0.65 * max(0.0, 7.24 - pH) * (1.0 + 0.55 * age) + 0.50 * max(0.0, -dpH)
            self._vfa_hat = 0.60 * soft_vfa + 0.40 * self._vfa_hat
            self._ch4_yield_hat = 0.80 * self._ch4_yield_hat + 0.20 * np.clip(ch4_now / q_prev, 4.0, 35.0)

    def _rollout_cost(self, a_seq: np.ndarray, obs: np.ndarray, base: BaseADM1Env) -> float:
        """Evaluate H-step receding-horizon objective over normalized move blocks."""
        u_prev = self._u_prev_from_obs(obs)
        dt = self.dt
        V_liq = float(base.params.V_liq)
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
                cod_in = 57.0 + 48.0 * max(0.0, 7.22 - pH) + 28.0 * max(0.0, vfa - 0.45) + 180.0 * max(0.0, 0.61 - y_ch4)
            ch4_rate = float(obs[0] * np.clip(obs[1], 0.4, 0.78))
            price = 0.11

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k // 2)
                u_tgt = base.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -base.u_max_ramp, base.u_max_ramp), base.u_low, base.u_high)
                q_ad, alk_dose = float(u[0]), float(u[1])
                D = q_ad / V_liq

                acid_in = D * max(cod_in - 26.0, 8.0) * 0.45
                i_ph = 1.0 / (1.0 + 10.0 ** (3.0 * (6.5 - pH)))
                meth_rate = 1.45 * (vfa / (0.28 + vfa)) * i_ph
                vfa = max(0.05, vfa + dt * (acid_in - meth_rate - D * vfa))
                alk = np.clip(alk + dt * (D * (0.028 + alk_dose - alk) - 0.018 * max(0.0, vfa - 0.35)), 0.015, 0.25)
                pH = float(np.clip(7.45 + 1.15 * np.log10(max(alk, 0.015) / 0.14) - 0.40 * max(0.0, vfa - 0.35), 4.5, 8.2))
                ch4_target = max(250.0, q_ad * self._ch4_yield_hat * (cod_in / 57.0) ** 0.50 * i_ph)
                ch4_rate = ch4_rate + (dt / 0.80) * (ch4_target - ch4_rate)

                rev = ch4_rate * dt * CH4_KWH_ELEC_PER_NM3 * price
                opex = (0.25 * q_ad + 120.0 * q_ad * alk_dose + 0.85 * max(0.0, 170.0 - q_ad)) * dt
                pen = (
                    600.0 * max(0.0, 6.85 - pH) ** 2
                    + 260.0 * max(0.0, 6.85 - pH)
                    + 260.0 * max(0.0, vfa - 1.10)
                    + 120.0 * max(0.0, vfa - 0.85) ** 2
                    + 0.4 * float(np.sum((a_seq[b_idx] - base.physical_to_action(u_prev)) ** 2))
                )
                cost -= (rev - opex - pen) / 100.0
                u_prev = u

        elif self.scenario == "FlexBiogas-v0":
            q_gas, y_ch4, pH, vfa, soc = float(obs[0]), float(obs[1]), float(obs[2]), float(self._vfa_hat), float(obs[4])
            ch4_rate = q_gas * np.clip(y_ch4, 0.45, 0.78)
            prices_obs = obs[5:10]
            p_avg = float(np.mean(prices_obs))
            cap = float(getattr(base, "GAS_STORE_CAP_NM3", 2400.0))

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k)
                u_tgt = base.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -base.u_max_ramp, base.u_max_ramp), base.u_low, base.u_high)
                q_ad, q_chp = float(u[0]), float(u[1])
                D = q_ad / V_liq
                # Exact diurnal wrap: prices_obs[0..4] = p(t..t+4); k>=5 wraps in-phase by mod 4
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

                rev = ch4_disp * CH4_KWH_ELEC_PER_NM3 * p_k
                opex = 0.72 * q_ad * dt + 0.015 * ch4_disp * CH4_KWH_ELEC_PER_NM3 + 0.25 * flared
                pen = (
                    1600.0 * (max(0.0, 0.18 - soc) + max(0.0, soc - 0.82))
                    + 6000.0 * (max(0.0, 0.15 - soc) ** 2 + max(0.0, soc - 0.85) ** 2)
                    + 220.0 * max(0.0, vfa - 1.15)
                    + 400.0 * max(0.0, 6.80 - pH)
                )
                cost -= (rev - opex - pen) / 100.0
                u_prev = u
            # Terminal stored gas value capped at 0.80, matched to env settlement reference
            soc_valued = min(soc, 0.80)
            cost -= (soc_valued * cap * CH4_KWH_ELEC_PER_NM3 * max(p_avg, 0.03) * 0.90) / 100.0

        elif self.scenario == "CoDigestionAmmonia-v0":
            pH = float(obs[3])
            vfa = float(self._vfa_hat)
            tan = float(obs[5])
            ch4_rate = float(obs[0] * np.clip(obs[1], 0.4, 0.78))
            price = 0.11
            ka_in = base.params.K_a_IN

            for k in range(self.horizon):
                b_idx = min(n_blocks - 1, k // 2)
                u_tgt = base.action_to_physical(a_seq[b_idx])
                u = np.clip(u_prev + np.clip(u_tgt - u_prev, -base.u_max_ramp, base.u_max_ramp), base.u_low, base.u_high)
                q_a, q_b = float(u[0]), float(u[1])
                q_tot = q_a + q_b
                D = q_tot / V_liq
                frac_a = q_a / max(q_tot, 1.0)
                frac_b = 1.0 - frac_a

                tan_in_eff = 0.38 * frac_a + 0.025 * frac_b
                tan = max(0.01, tan + dt * D * (tan_in_eff - tan))
                pH = float(np.clip(7.40 + 0.45 * (frac_a - 0.45) - 0.35 * max(0.0, vfa - 0.40), 4.8, 8.2))
                sh = 10.0 ** (-pH)
                nh3 = tan * ka_in / (ka_in + sh)

                i_nh3 = 1.0 / (1.0 + nh3 / 0.0018)
                i_ph = 1.0 / (1.0 + 10.0 ** (3.0 * (6.5 - pH)))
                acid_load = D * (32.0 * frac_a + 68.0 * frac_b)
                meth_cap = 1.95 * (vfa / (0.25 + vfa)) * (i_nh3 / 0.305) * i_ph
                vfa = max(0.05, vfa + dt * (acid_load - meth_cap - D * vfa))

                ch4_tgt = max(300.0, (13.0 * q_a + 24.0 * q_b) * min(1.3, (i_nh3 / 0.305) ** 0.55) * i_ph)
                ch4_rate = ch4_rate + (dt / 0.90) * (ch4_tgt - ch4_rate)

                rev = ch4_rate * dt * CH4_KWH_ELEC_PER_NM3 * price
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

    def act(self, obs: np.ndarray, env: BaseADM1Env | None = None) -> np.ndarray:
        assert env is not None
        base = env.unwrapped
        self._update_estimator(obs)

        n_blocks = 4 if self.scenario == "FlexBiogas-v0" else 3
        u_prev = self._u_prev_from_obs(obs)
        a_prev = base.physical_to_action(u_prev).astype(np.float64)

        # Restrict step-0 optimization box to the ramp-reachable envelope to prevent zero-gradient L-BFGS-B plateaus
        u0_lo = np.maximum(base.u_low, u_prev - base.u_max_ramp)
        u0_hi = np.minimum(base.u_high, u_prev + base.u_max_ramp)
        a0_lo = base.physical_to_action(u0_lo).astype(np.float64)
        a0_hi = base.physical_to_action(u0_hi).astype(np.float64)

        bounds: list[tuple[float, float]] = [(float(a0_lo[0]), float(a0_hi[0])), (float(a0_lo[1]), float(a0_hi[1]))]
        bounds.extend([(-1.0, 1.0)] * (2 * (n_blocks - 1)))

        if self.scenario == "FlexBiogas-v0":
            ch4_now = float(obs[0] * np.clip(obs[1], 0.45, 0.78))
            soc_now = float(obs[4])
            p4 = obs[5:9]
            p_mean = float(np.mean(obs[5:10]))
            q_chp_init = np.clip(ch4_now + 3000.0 * (soc_now - 0.50) + 1600.0 * np.tanh((p4 - p_mean) / 0.045), base.u_low[1], base.u_high[1])
            q_ad_init = np.full(4, 220.0 if soc_now < 0.72 else 140.0)
            x0_safe = np.concatenate([base.physical_to_action(np.array([q_ad_init[i], q_chp_init[i]])) for i in range(4)]).astype(np.float64)
            if self._a_plan is not None and len(self._a_plan) == n_blocks * 2:
                x0_prev = np.concatenate([self._a_plan[2:], self._a_plan[-2:]])
                c_prev = self._rollout_cost(x0_prev.reshape(n_blocks, 2), obs, base)
                c_safe = self._rollout_cost(x0_safe.reshape(n_blocks, 2), obs, base)
                x0 = x0_prev if c_prev <= c_safe else x0_safe
            else:
                x0 = x0_safe
        elif self._a_plan is None or len(self._a_plan) != n_blocks * 2:
            x0 = np.tile(a_prev, n_blocks)
        else:
            x0 = np.concatenate([self._a_plan[2:], self._a_plan[-2:]])

        # Project x0 into ramp-reachable bounds for block 0
        x0[0] = np.clip(x0[0], a0_lo[0], a0_hi[0])
        x0[1] = np.clip(x0[1], a0_lo[1], a0_hi[1])

        res = minimize(
            lambda x: self._rollout_cost(x.reshape(n_blocks, 2), obs, base),
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 28, "ftol": 1e-4},
        )
        self._a_plan = np.clip(res.x, -1.0, 1.0)
        return self._a_plan[:2].astype(np.float32)


class NMPCOracleController(BaseController):
    """Explicitly labeled Finite-Horizon NMPC-Oracle upper bound (H=4 steps = 24h).

    Accesses true noise-free 35-state ADM1 vector, exact BSM2-ADM1 ODE solver,
    and exact future disturbance realizations over horizon H=4 steps (24h).
    Solves a continuous multi-block receding-horizon nonlinear optimal control problem
    with warm-started multi-scale coordinate/pattern refinement over ALL move blocks.
    """

    name = "NMPC-Oracle"

    def __init__(self, scenario: str, horizon: int = 4, dt: float = 0.25) -> None:
        self.scenario = scenario.removeprefix("ADM1-")
        self.horizon = int(horizon)
        self.dt = float(dt)
        self._best_blocks: np.ndarray | None = None

    def reset(self) -> None:
        self._best_blocks = None

    def _simulate_horizon(self, u_blocks: np.ndarray, base: BaseADM1Env) -> float:
        """Exact nonlinear BSM2-ADM1 rollout over H=4 steps using true state & exact disturbances."""
        assert base._disturbances is not None
        y = base._state.copy()
        u_prev = base._u_prev.copy()
        step0 = base._step_idx
        soc = float(getattr(base, "_gas_soc", 0.50))
        cap = float(getattr(base, "GAS_STORE_CAP_NM3", 2400.0))
        p_arr = base.solver.params_arr
        is_flex = self.scenario == "FlexBiogas-v0"
        total_obj = 0.0

        for h in range(self.horizon):
            k = step0 + h
            u_tgt = u_blocks[h] if is_flex else u_blocks[0 if h < 2 else 1]
            u = np.clip(u_prev + np.clip(u_tgt - u_prev, -base.u_max_ramp, base.u_max_ramp), base.u_low, base.u_high)
            q_in, inf = base._build_influent_and_flow(u, k)

            y_nxt, status, _, _ = integrate_sdirk4(y, self.dt, q_in, inf, p_arr, 1e-6, 1e-8, 500, 0.0)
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

            # Evaluate pure economic profit + exact hard constraint barrier (no double-counting of soft penalty)
            _, eval_info = base._evaluate_step(u, obs_p, extra, k)
            econ_step = float(eval_info["net_profit_eur"]) / 100.0
            vfa = obs_p["vfa_tot"]
            pH = obs_p["pH"]
            nh3 = obs_p["S_nh3"]

            # Exact scenario constraint barriers with slight terminal anticipation margin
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

        # Terminal gasholder valuation aligned with FlexBiogasEnv settlement price (0.11 EUR/kWh)
        if is_flex:
            total_obj += (min(soc, 0.88) * cap * CH4_KWH_ELEC_PER_NM3 * 0.11) / 100.0

        return float(-total_obj)

    def _warm_start_candidates(self, base: BaseADM1Env) -> list[np.ndarray]:
        lo, hi = base.u_low, base.u_high
        H = self.horizon
        if self.scenario == "FlexBiogas-v0":
            assert base._disturbances is not None
            k0 = base._step_idx
            pH = base._disturbances.price_seq[k0 : k0 + H]
            p_mean = float(np.mean(pH))
            ch4_now = float(base._obs_phys.get("q_ch4_stp", 2350.0))
            soc_now = float(getattr(base, "_gas_soc", 0.50))
            soc_fb = 3000.0 * (soc_now - 0.50)
            chp_arb = np.clip(ch4_now + soc_fb + 2400.0 * np.tanh((pH - p_mean) / 0.030), lo[1], hi[1])
            cands = [
                np.column_stack([np.full(H, 260.0), chp_arb]),
                np.column_stack([np.full(H, 260.0), np.clip(chp_arb + 700.0, lo[1], hi[1])]),
                np.column_stack([np.full(H, 260.0), np.clip(chp_arb - 700.0, lo[1], hi[1])]),
                np.column_stack([np.full(H, 200.0), chp_arb]),
            ]
            if self._best_blocks is not None and self._best_blocks.shape == (H, 2):
                cands.insert(0, np.vstack([self._best_blocks[1:], self._best_blocks[-1:]]))
            return cands

        cands = [
            np.vstack([base._u_prev, base._u_prev]),
            np.vstack([[hi[0], lo[1]], [hi[0], lo[1]]]),
            np.vstack([[lo[0], hi[1]], [lo[0], hi[1]]]),
        ]
        if self.scenario == "CoDigestionAmmonia-v0":
            cands.extend([
                np.vstack([[115.0, 145.0], [115.0, 145.0]]),
                np.vstack([[75.0, 155.0], [75.0, 155.0]]),
                np.vstack([[135.0, 95.0], [135.0, 95.0]]),
            ])
        if self._best_blocks is not None and self._best_blocks.shape == (2, 2):
            cands.insert(0, np.vstack([self._best_blocks[1], self._best_blocks[1]]))
            cands.insert(1, self._best_blocks.copy())
        return cands

    def act(self, obs: np.ndarray, env: BaseADM1Env | None = None) -> np.ndarray:
        assert env is not None
        base = env.unwrapped
        is_flex = self.scenario == "FlexBiogas-v0"

        cands = self._warm_start_candidates(base)
        best_cost = 1.0e18
        cur = cands[0].copy()
        for cand in cands:
            c = self._simulate_horizon(cand, base)
            if c < best_cost:
                best_cost = c
                cur = cand.copy()

        # Continuous multi-scale Hooke-Jeeves / pattern search refinement over ALL decision blocks
        span = base.u_high - base.u_low
        n_blocks = cur.shape[0]
        for scale in (0.18, 0.06):
            for b in range(n_blocks):
                for d in range(2):
                    # In FlexBiogas, optimize feed as 2 blocks (0..1, 2..3) and CHP per step (0..3)
                    if is_flex and d == 0 and b in (1, 3):
                        continue
                    step_d = scale * span[d]
                    for sgn in (-1.0, 1.0):
                        trial = cur.copy()
                        if is_flex and d == 0:
                            trial[b : b + 2, 0] = np.clip(trial[b : b + 2, 0] + sgn * step_d, base.u_low[0], base.u_high[0])
                        else:
                            trial[b, d] = np.clip(trial[b, d] + sgn * step_d, base.u_low[d], base.u_high[d])
                        c = self._simulate_horizon(trial, base)
                        if c < best_cost:
                            best_cost = c
                            cur = trial
                            break

        self._best_blocks = cur.copy()
        return base.physical_to_action(cur[0])
