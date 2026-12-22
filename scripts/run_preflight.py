#!/usr/bin/env python3
"""Preflight smoke test (<2 min): verify classical/MPC/Oracle on all 4 scenarios + short RL on OLRShock."""

from __future__ import annotations

import time
import numpy as np

import adm1_gym  # noqa: F401
from adm1_gym import EVAL_ID_SEEDS, EVAL_OOD_SEEDS, SCENARIO_REGISTRY
from adm1_gym.controllers import (
    build_classical_controller,
    evaluate_controller,
    evaluate_privileged_controller,
    train_rl_controller,
)


def main() -> None:
    t_all = time.perf_counter()
    print("=== Preflight 1: PI, MPC, NMPC-Oracle across all 4 scenarios (1 ID + 1 OOD ep) ===")
    for env_id in SCENARIO_REGISTRY:
        for ctrl_name in ("PI", "MPC", "NMPC-Oracle"):
            ctrl = build_classical_controller(env_id, ctrl_name)
            eval_fn = evaluate_privileged_controller if getattr(ctrl, "is_privileged", False) else evaluate_controller
            r_id, _ = eval_fn(env_id, ctrl, "eval_id", (EVAL_ID_SEEDS[0],))
            r_ood, _ = eval_fn(env_id, ctrl, "eval_ood", (EVAL_OOD_SEEDS[0],))
            m_id, m_ood = r_id[0], r_ood[0]
            print(
                f"{env_id:26s} | {ctrl_name:11s} | "
                f"ID: prof={m_id['net_profit_eur']:7.0f} viol={m_id['violation_rate_pct']:5.1f}% crash={int(m_id['crashed'])} ({m_id['eval_wall_time_s']:.2f}s) | "
                f"OOD: prof={m_ood['net_profit_eur']:7.0f} viol={m_ood['violation_rate_pct']:5.1f}% crash={int(m_ood['crashed'])} ({m_ood['eval_wall_time_s']:.2f}s)"
            )

    print("\n=== Preflight 2: Short RL smoke test on ADM1-OLRShock-v0 (9,600 steps, seed=0) ===")
    for algo in ("PPO", "SAC", "TD3", "PPO-Lag", "SAC-Shield"):
        ctrl, stats, _ = train_rl_controller("ADM1-OLRShock-v0", algo, seed=0, total_timesteps=9_600)
        use_shield = algo == "SAC-Shield"
        r_id, _ = evaluate_controller("ADM1-OLRShock-v0", ctrl, "eval_id", EVAL_ID_SEEDS[:3], use_shield=use_shield)
        r_ood, _ = evaluate_controller("ADM1-OLRShock-v0", ctrl, "eval_ood", EVAL_OOD_SEEDS[:3], use_shield=use_shield)
        id_prof = np.mean([r["net_profit_eur"] for r in r_id])
        id_viol = np.mean([r["violation_rate_pct"] for r in r_id])
        id_sh = np.mean([r["shield_intervention_pct"] for r in r_id])
        ood_prof = np.mean([r["net_profit_eur"] for r in r_ood])
        ood_viol = np.mean([r["violation_rate_pct"] for r in r_ood])
        ood_sh = np.mean([r["shield_intervention_pct"] for r in r_ood])
        print(
            f"{algo:11s} | train={stats['train_wall_time_s']:5.1f}s | "
            f"ID: prof={id_prof:7.0f} viol={id_viol:5.1f}% sh={id_sh:5.1f}% | "
            f"OOD: prof={ood_prof:7.0f} viol={ood_viol:5.1f}% sh={ood_sh:5.1f}%"
        )

    print(f"\nPreflight completed in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
