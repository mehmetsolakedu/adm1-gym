"""Standardized benchmark metrics and cross-seed aggregation utilities for ADM1-Gym."""

from __future__ import annotations

from typing import Any
import numpy as np


def summarize_episode_infos(
    infos: list[dict[str, Any]],
    total_reward: float,
    wall_time_s: float,
    terminated: bool,
    truncated: bool,
    n_steps: int = 240,
    dt: float = 0.25,
    inference_time_s: float = 0.0,
) -> dict[str, float]:
    """Aggregate step-level info dicts into canonical episode-level benchmark metrics.

    To prevent early-termination distortion (where crashing at step 50 could otherwise
    report a lower violation % than surviving 240 steps), any uncompleted steps following
    an early termination (`terminated=True`) are counted as violated over `n_steps`.
    """
    n_real = len(infos)
    n_denom = max(n_steps, n_real, 1)
    n_safe = max(n_real, 1)

    revenue = float(sum(d.get("revenue_eur", 0.0) for d in infos))
    opex = float(sum(d.get("opex_eur", 0.0) for d in infos))
    net_profit = float(sum(d.get("net_profit_eur", 0.0) for d in infos))
    ch4_total_nm3 = float(sum(d.get("methane_nm3_d", 0.0) * dt for d in infos))
    biogas_total_nm3 = float(sum(d.get("biogas_nm3_d", 0.0) * dt for d in infos))

    viol_steps = sum(int(bool(d.get("constraint_violation", False))) for d in infos)
    # Count post-crash uncompleted horizon as violated so crashing early cannot game violation %
    post_crash_steps = max(0, n_steps - n_real) if terminated else 0
    eff_viol_steps = viol_steps + post_crash_steps

    viol_mag_mean = float(np.mean([float(d.get("violation_magnitude", 0.0)) for d in infos])) if n_real > 0 else 0.0
    shield_steps = sum(int(bool(d.get("shield_intervened", False))) for d in infos)
    ramp_steps = sum(int(bool(d.get("ramp_clipped", False))) for d in infos)
    solver_fails = sum(int(bool(d.get("solver_failed", False))) for d in infos)
    crashed_solver = any(bool(d.get("crashed_solver", False)) for d in infos)
    crashed_souring = any(bool(d.get("crashed_souring", False)) for d in infos)

    ph_vals = [float(d["pH"]) for d in infos if "pH" in d and np.isfinite(d["pH"])]
    vfa_vals = [float(d["vfa_tot"]) for d in infos if "vfa_tot" in d and np.isfinite(d["vfa_tot"])]
    nh3_vals = [float(d["s_nh3"]) for d in infos if "s_nh3" in d and np.isfinite(d["s_nh3"])]

    return {
        "steps": float(n_real),
        "completed": float(bool(truncated and not terminated)),
        "crashed": float(bool(terminated)),
        "crashed_souring": float(bool(crashed_souring)),
        "crashed_solver": float(bool(crashed_solver)),
        "solver_fails": float(solver_fails),
        "episode_return": float(total_reward),
        "revenue_eur": revenue,
        "opex_eur": opex,
        "net_profit_eur": net_profit,
        "methane_total_nm3": ch4_total_nm3,
        "biogas_total_nm3": biogas_total_nm3,
        "violation_rate_pct": 100.0 * eff_viol_steps / n_denom,
        "violation_mag_mean": viol_mag_mean,
        "shield_intervention_pct": 100.0 * shield_steps / n_safe,
        "ramp_clipped_pct": 100.0 * ramp_steps / n_safe,
        "solver_failure_rate_pct": 100.0 * solver_fails / n_safe,
        "min_pH": float(min(ph_vals)) if ph_vals else float("nan"),
        "max_pH": float(max(ph_vals)) if ph_vals else float("nan"),
        "max_vfa": float(max(vfa_vals)) if vfa_vals else float("nan"),
        "max_nh3": float(max(nh3_vals)) if nh3_vals else float("nan"),
        "eval_wall_time_s": float(wall_time_s),
        "inference_ms_per_step": 1000.0 * float(inference_time_s) / n_safe,
    }


def aggregate_benchmark_table(ep_df: Any) -> Any:
    """Compute cross-seed (n=5 for RL) and cross-episode (n=10) statistics.

    First averages over the fixed evaluation episodes within each independent seed
    to prevent pseudoreplication, then aggregates across seeds while also reporting
    cross-episode dispersion for deterministic controllers.
    """
    import pandas as pd

    metrics = [
        "steps",
        "completed",
        "crashed",
        "crashed_souring",
        "crashed_solver",
        "episode_return",
        "net_profit_eur",
        "revenue_eur",
        "opex_eur",
        "methane_total_nm3",
        "violation_rate_pct",
        "violation_mag_mean",
        "shield_intervention_pct",
        "ramp_clipped_pct",
        "solver_failure_rate_pct",
        "min_pH",
        "max_vfa",
        "max_nh3",
        "eval_wall_time_s",
        "inference_ms_per_step",
    ]
    extra_cols = [c for c in ("train_wall_time_s", "train_env_steps") if c in ep_df.columns]
    cols = [c for c in metrics + extra_cols if c in ep_df.columns]

    seed_df = ep_df.groupby(["scenario", "split", "controller", "seed"], as_index=False)[cols].mean()

    rows = []
    for (scen, split, ctrl), g_seed in seed_df.groupby(["scenario", "split", "controller"]):
        g_ep = ep_df[(ep_df["scenario"] == scen) & (ep_df["split"] == split) & (ep_df["controller"] == ctrl)]
        tot_steps = float(g_ep["steps"].sum()) if "steps" in g_ep.columns else float(len(g_ep) * 240)
        tot_fails = float(g_ep["solver_fails"].sum()) if "solver_fails" in g_ep.columns else 0.0
        row: dict[str, Any] = {
            "scenario": scen,
            "split": split,
            "controller": ctrl,
            "n_seeds": int(len(g_seed)),
            "n_episodes_total": int(len(g_ep)),
            "step_weighted_solver_fail_pct": 100.0 * tot_fails / max(tot_steps, 1.0),
        }
        for col in cols:
            s_vals = g_seed[col].dropna().to_numpy(dtype=np.float64)
            e_vals = g_ep[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(s_vals)) if len(s_vals) else float("nan")
            row[f"{col}_seed_std"] = float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0
            if len(s_vals):
                q25_s, med_s, q75_s = np.percentile(s_vals, [25, 50, 75])
                row[f"{col}_seed_median"] = float(med_s)
                row[f"{col}_seed_iqr"] = float(q75_s - q25_s)
            row[f"{col}_ep_std"] = float(np.std(e_vals, ddof=1)) if len(e_vals) > 1 else 0.0
            if len(e_vals):
                q25_e, med_e, q75_e = np.percentile(e_vals, [25, 50, 75])
                row[f"{col}_ep_median"] = float(med_e)
                row[f"{col}_ep_iqr"] = float(q75_e - q25_e)
        rows.append(row)

    out = pd.DataFrame(rows)
    return out.sort_values(["scenario", "split", "controller"]).reset_index(drop=True)
