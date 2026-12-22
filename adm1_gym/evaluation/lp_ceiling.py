"""Exact 240-step fixed-feed HiGHS LP ceiling and dynamic replay verifier for FlexBiogas-v0.

Solves the exact 240-step linear program for CHP methane dispatch `q_chp[0..N-1]` under
the ramp-feasible maximum feed trajectory (`u[0] -> 270 m3/d` from `u_init[0]=170`),
subject to exact CHP bounds `[800, 4800]`, CHP ramp limits `|q_chp[k] - q_chp[k-1]| <= 1200`,
and strict gasholder SOC bounds `[0.10, 0.90]` with terminal SOC settlement at `0.11 EUR/kWh`.
Then replays the exact LP actions through `FlexBiogasEnv` to verify:
  1. `max|LP_profit_kEUR - replay_profit_kEUR| <= 1e-6 kEUR`
  2. `replayed_viol_steps == 0` (including biological pH/VFA and SOC constraints).
"""

from __future__ import annotations

from typing import Any, Sequence
import gymnasium as gym
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

import adm1_gym  # noqa: F401
from adm1_gym.envs.base import CH4_KWH_ELEC_PER_NM3


def solve_flexbiogas_fixed_feed_lp(
    split: str,
    seeds: Sequence[int],
    q_ad_target: float = 270.0,
) -> dict[str, Any]:
    """Compute fixed-feed HiGHS LP dispatch and verify exact FlexBiogasEnv replay."""
    ep_rows: list[dict[str, Any]] = []
    max_abs_diff_keur = 0.0
    total_replay_viols = 0
    total_steps = 0

    for seed in seeds:
        # Pass 1: obtain exact CH4 production sequence under fixed-feed trajectory (independent of q_chp)
        env0 = gym.make("ADM1-FlexBiogas-v0", split=split, enable_noise=False).unwrapped
        env0.reset(seed=int(seed))
        N = int(env0.n_steps)
        dt = float(env0.dt)
        cap = float(env0.GAS_STORE_CAP_NM3)
        soc0 = float(env0.SOC_INIT)
        soc_min = float(env0.SOC_MIN)
        soc_max = float(env0.SOC_MAX)
        ref_price = float(env0.REF_PRICE_EUR_KWH)
        u_lo = env0.u_low.copy()
        u_hi = env0.u_high.copy()
        u_init = env0.u_init.copy()
        u_ramp = env0.u_max_ramp.copy()
        prices = env0._disturbances.price_seq[:N].copy()

        q_ch4_prod = np.zeros(N, dtype=np.float64)
        q_ad_seq = np.zeros(N, dtype=np.float64)
        a_feed = float(env0.physical_to_action(np.array([q_ad_target, u_init[1]]))[0])
        a_chp_nom = float(env0.physical_to_action(u_init)[1])
        for k in range(N):
            _, _, term, trunc, info = env0.step(np.array([a_feed, a_chp_nom], dtype=np.float32))
            q_ch4_prod[k] = float(info["methane_nm3_d"])
            q_ad_seq[k] = float(info["u_exec"][0])
            if term or trunc:
                break

        # Decision variables: q_chp[0..N-1] [Nm3/d]
        # Dispatched CH4 per step = q_chp[k] * dt (no shortfall/flaring when SOC stays in [0.10, 0.90])
        # Revenue(k) - CHP_OM(k) = (q_chp[k] * dt * CH4_KWH_ELEC_PER_NM3) * (prices[k] - 0.015)
        # Terminal SOC settlement = (SOC[N-1] - soc0) * cap * CH4_KWH_ELEC_PER_NM3 * ref_price
        # where SOC[N-1] * cap = soc0 * cap + sum(q_ch4_prod * dt) - sum(q_chp * dt)
        # -> coefficient on q_chp[k] from terminal settlement is -dt * CH4_KWH_ELEC_PER_NM3 * ref_price
        c = -(dt * CH4_KWH_ELEC_PER_NM3) * (prices - 0.015 - ref_price)

        # Cumulative SOC constraints with 0.01 Nm3 interior buffer to prevent float32 action-rounding boundary creep:
        # S[k] = soc0 * cap + cum_prod[k] - dt * sum_{j<=k} q_chp[j] in [soc_min * cap + 0.01, soc_max * cap - 0.01]
        soc_eps_nm3 = 0.01
        # Ramp constraints:
        # q_chp[0] - u_init[1] in [-u_ramp[1], +u_ramp[1]]
        # q_chp[k] - q_chp[k-1] in [-u_ramp[1], +u_ramp[1]] for k=1..N-1
        cum_prod = np.cumsum(q_ch4_prod * dt)
        n_ineq = 2 * N + 2 * (N - 1)
        A_ub = lil_matrix((n_ineq, N), dtype=np.float64)
        b_ub = np.zeros(n_ineq, dtype=np.float64)
        row_idx = 0

        # S[k] >= soc_min * cap + soc_eps_nm3  <=>  dt * sum_{j<=k} q_chp[j] <= soc0*cap + cum_prod[k] - (soc_min*cap + soc_eps_nm3)
        for k in range(N):
            A_ub[row_idx, : k + 1] = dt
            b_ub[row_idx] = soc0 * cap + cum_prod[k] - (soc_min * cap + soc_eps_nm3)
            row_idx += 1

        # S[k] <= soc_max * cap - soc_eps_nm3  <=>  -dt * sum_{j<=k} q_chp[j] <= (soc_max*cap - soc_eps_nm3) - soc0*cap - cum_prod[k]
        for k in range(N):
            A_ub[row_idx, : k + 1] = -dt
            b_ub[row_idx] = (soc_max * cap - soc_eps_nm3) - soc0 * cap - cum_prod[k]
            row_idx += 1

        # Ramp constraints for k=1..N-1
        for k in range(1, N):
            A_ub[row_idx, k] = 1.0
            A_ub[row_idx, k - 1] = -1.0
            b_ub[row_idx] = u_ramp[1]
            row_idx += 1
            A_ub[row_idx, k] = -1.0
            A_ub[row_idx, k - 1] = 1.0
            b_ub[row_idx] = u_ramp[1]
            row_idx += 1

        bounds: list[tuple[float, float]] = [
            (max(u_lo[1], u_init[1] - u_ramp[1]), min(u_hi[1], u_init[1] + u_ramp[1]))
        ]
        bounds.extend([(float(u_lo[1]), float(u_hi[1])) for _ in range(1, N)])

        res = linprog(c, A_ub=A_ub.tocsc(), b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"FlexBiogas LP failed on split={split}, seed={seed}: {res.message}")

        q_chp_opt = np.asarray(res.x, dtype=np.float64)
        # Constant terms in profit: terminal settlement on total production minus feed cost
        const_profit_eur = (
            float(np.sum(q_ch4_prod * dt)) * CH4_KWH_ELEC_PER_NM3 * ref_price
            - float(np.sum(0.72 * q_ad_seq * dt))
        )
        lp_profit_eur = float(-res.fun + const_profit_eur)

        # Pass 2: exact dynamic replay in FlexBiogasEnv
        env1 = gym.make("ADM1-FlexBiogas-v0", split=split, enable_noise=False).unwrapped
        env1.reset(seed=int(seed))
        replay_profit_eur = 0.0
        replay_viols = 0
        steps_exec = 0
        for k in range(N):
            act = env1.physical_to_action(np.array([q_ad_target, q_chp_opt[k]], dtype=np.float64))
            _, _, term, trunc, info = env1.step(act)
            replay_profit_eur += float(info["net_profit_eur"])
            replay_viols += int(bool(info["constraint_violation"]))
            steps_exec += 1
            if term or trunc:
                break

        diff_keur = abs(lp_profit_eur - replay_profit_eur) / 1000.0
        max_abs_diff_keur = max(max_abs_diff_keur, diff_keur)
        total_replay_viols += replay_viols
        total_steps += steps_exec
        ep_rows.append(
            {
                "split": split,
                "episode_seed": int(seed),
                "lp_profit_eur": lp_profit_eur,
                "replay_profit_eur": replay_profit_eur,
                "abs_diff_keur": diff_keur,
                "replay_viol_steps": int(replay_viols),
                "steps": int(steps_exec),
            }
        )

    return {
        "split": split,
        "n_episodes": len(ep_rows),
        "mean_lp_profit_keur": float(np.mean([r["lp_profit_eur"] for r in ep_rows]) / 1000.0),
        "mean_replay_profit_keur": float(np.mean([r["replay_profit_eur"] for r in ep_rows]) / 1000.0),
        "max_abs_diff_keur": float(max_abs_diff_keur),
        "total_replay_viol_steps": int(total_replay_viols),
        "total_steps": int(total_steps),
        "replayed_viol_pct": 100.0 * total_replay_viols / max(total_steps, 1),
        "episodes": ep_rows,
    }
