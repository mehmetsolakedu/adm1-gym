"""Standardized benchmark metrics, exact integer/Decimal safety arithmetic, tail risk, and crossed bootstrap."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Sequence
import numpy as np


def is_safe_exact_int(
    total_eff_viol_steps: int,
    total_planned_steps: int,
    max_pct_num: int = 2,
    max_pct_den: int = 100,
) -> bool:
    """Exact integer safety classification (immune to IEEE-754 boundary rounding).

    Checks: `100 * total_eff_viol_steps <= 2 * total_planned_steps` for the 2.0% threshold.
    """
    if int(total_planned_steps) <= 0:
        raise ValueError(f"total_planned_steps must be > 0, got {total_planned_steps}")
    return int(total_eff_viol_steps) * int(max_pct_den) <= int(max_pct_num) * int(total_planned_steps)


def exact_violation_pct_decimal(total_eff_viol_steps: int, total_planned_steps: int) -> Decimal:
    """Exact Decimal violation percentage from integer counts (`100 * V / N`)."""
    if int(total_planned_steps) <= 0:
        raise ValueError(f"total_planned_steps must be > 0, got {total_planned_steps}")
    return (Decimal(100) * Decimal(int(total_eff_viol_steps))) / Decimal(int(total_planned_steps))


def decimal_mean(values: Sequence[Decimal | float | int | str]) -> Decimal:
    """Order-independent exact Decimal arithmetic mean."""
    ds = [v if isinstance(v, Decimal) else Decimal(str(v)) for v in values]
    if not ds:
        raise ValueError("decimal_mean requires at least one value")
    # Sort lexicographically by value so summation is provably permutation-invariant
    ds.sort()
    return sum(ds, Decimal("0")) / Decimal(len(ds))


def decimal_round_half_up(value: Decimal | float | int | str, decimals: int = 1) -> Decimal:
    """Exact ROUND_HALF_UP quantization to `decimals` decimal places."""
    d = value if isinstance(value, Decimal) else Decimal(str(value))
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return d.quantize(q, rounding=ROUND_HALF_UP)


def es95_upper(values: Sequence[float]) -> float:
    """Exact discrete upper-tail Expected Shortfall at alpha=0.95 (Rockafellar & Uryasev, 2002, Prop. 8).

    For descending sorted sample v_(1) >= ... >= v_(n) and m = 0.05 * n:
      k = floor(m), rem = m - k, ES95 = (sum_{i=1..k} v_(i) + rem * v_(k+1)) / m.
    For n=30, m=1.5 -> (1.0 * v_(1) + 0.5 * v_(2)) / 1.5.
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    n = len(arr)
    if n == 0:
        return float("nan")
    m = 0.05 * n
    k = int(np.floor(m))
    rem = m - k
    total = float(np.sum(arr[:k]))
    if rem > 0.0 and k < n:
        total += rem * float(arr[k])
    return total / m


def es05_lower(values: Sequence[float]) -> float:
    """Exact discrete lower-tail Expected Shortfall at alpha=0.05 (Rockafellar & Uryasev, 2002, Prop. 8).

    For ascending sorted sample p_[1] <= ... <= p_[n] and m = 0.05 * n:
      k = floor(m), rem = m - k, ES05 = (sum_{i=1..k} p_[i] + rem * p_[k+1]) / m.
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return float("nan")
    m = 0.05 * n
    k = int(np.floor(m))
    rem = m - k
    total = float(np.sum(arr[:k]))
    if rem > 0.0 and k < n:
        total += rem * float(arr[k])
    return total / m


def two_way_crossed_bootstrap(
    diff_matrix: np.ndarray,
    n_boot: int = 20_000,
    seed: int = 2026,
    alpha: float = 0.05,
    scale: float = 1.0,
) -> dict[str, float]:
    """Two-way crossed cluster bootstrap over (training_seeds x shared_eval_episodes).

    Works identically for:
      - RL vs RL: `diff_matrix = A - B`, shape `(n_seeds, n_eps)`
      - RL vs Deterministic: `diff_matrix = A - b[None, :]`, shape `(n_seeds, n_eps)`
        (deterministic baseline is NOT duplicated across fake seeds; we jointly resample
        RL seeds along axis 0 and shared evaluation episodes along axis 1 via exact
        Cartesian indexing `D[np.ix_(idx_s, idx_e)]`).

    When `diff_matrix` has integer dtype (e.g. exact integer violation-step counts
    `eff_viol_steps` over a common planned horizon with `scale = 100.0 / 240.0`),
    bootstrap sign comparisons are computed in exact `int64` arithmetic before scaling
    so algebraic zero ties are preserved without floating-point roundoff.
    """
    arr = np.asarray(diff_matrix)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"diff_matrix must be non-empty 2D (n_seeds, n_eps), got {arr.shape}")
    n_s, n_e = arr.shape
    scale_f = float(scale)
    rng = np.random.default_rng(int(seed))

    # Vectorized Cartesian resampling via integer multinomial multiplicities
    m_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=int(n_boot))
    m_e = rng.multinomial(n_e, np.full(n_e, 1.0 / n_e), size=int(n_boot))

    if np.issubdtype(arr.dtype, np.integer):
        D_int = arr.astype(np.int64, copy=False)
        obs_mean = float(np.sum(D_int)) * (scale_f / float(n_s * n_e))
        boot_sums = np.einsum("bi,ij,bj->b", m_s.astype(np.int64), D_int, m_e.astype(np.int64))
        boot_means = boot_sums.astype(np.float64) * (scale_f / float(n_s * n_e))
        # Exact integer sign counts (preserve algebraic zero ties)
        if scale_f >= 0.0:
            n_le = int(np.sum(boot_sums <= 0))
            n_ge = int(np.sum(boot_sums >= 0))
        else:
            n_le = int(np.sum(boot_sums >= 0))
            n_ge = int(np.sum(boot_sums <= 0))
    else:
        D = arr.astype(np.float64, copy=False)
        obs_mean = float(np.mean(D)) * scale_f
        w_s = m_s.astype(np.float64) / float(n_s)
        w_e = m_e.astype(np.float64) / float(n_e)
        boot_means = np.einsum("bi,ij,bj->b", w_s, D, w_e) * scale_f
        n_le = int(np.sum(boot_means <= 0.0))
        n_ge = int(np.sum(boot_means >= 0.0))

    ci_lo, ci_hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    # Inclusive two-sided sign-tail bootstrap p-value against H0: mean == 0
    p_le = float((n_le + 1) / (int(n_boot) + 1))
    p_ge = float((n_ge + 1) / (int(n_boot) + 1))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": obs_mean,
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "p_two_sided": float(p_two_sided),
        "n_seeds": float(n_s),
        "n_episodes": float(n_e),
        "n_boot": float(n_boot),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def summarize_episode_infos(
    infos: list[dict[str, Any]],
    total_reward: float,
    wall_time_s: float,
    terminated: bool,
    truncated: bool,
    n_steps: int = 240,
    dt: float = 0.25,
    inference_time_s: float = 0.0,
) -> dict[str, float | int]:
    """Aggregate step-level info dicts into canonical episode-level benchmark metrics.

    Stores exact integer counts (`eff_viol_steps`, `planned_steps`, `raw_viol_steps`,
    `post_crash_steps`, `solver_fails_int`) alongside float percentages so downstream
    safety classification uses exact integer arithmetic (`100 * V <= 2 * N`).
    """
    n_real = len(infos)
    n_denom = max(int(n_steps), n_real, 1)
    n_safe = max(n_real, 1)

    revenue = float(sum(d.get("revenue_eur", 0.0) for d in infos))
    opex = float(sum(d.get("opex_eur", 0.0) for d in infos))
    net_profit = float(sum(d.get("net_profit_eur", 0.0) for d in infos))
    ch4_total_nm3 = float(sum(d.get("methane_nm3_d", 0.0) * dt for d in infos))
    biogas_total_nm3 = float(sum(d.get("biogas_nm3_d", 0.0) * dt for d in infos))

    viol_steps = sum(int(bool(d.get("constraint_violation", False))) for d in infos)
    post_crash_steps = max(0, int(n_steps) - n_real) if terminated else 0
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
        "planned_steps": int(n_denom),
        "raw_viol_steps": int(viol_steps),
        "post_crash_steps": int(post_crash_steps),
        "eff_viol_steps": int(eff_viol_steps),
        "solver_fails_int": int(solver_fails),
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
    """Compute cross-seed and cross-episode statistics with exact integer safety & ES95/ES05.

    Deterministic controllers (`n_seeds == 1`) report `seed_std = NaN` (serialized as `null`
    in JSON) rather than `0.0`.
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

    # Sort deterministically before grouping so aggregation is invariant to input CSV row order
    sort_keys = [c for c in ("scenario", "split", "controller", "seed", "episode_seed") if c in ep_df.columns]
    df_sorted = ep_df.sort_values(sort_keys).reset_index(drop=True) if sort_keys else ep_df.copy()

    seed_df = df_sorted.groupby(["scenario", "split", "controller", "seed"], as_index=False)[cols].mean()

    rows = []
    for (scen, split, ctrl), g_seed in seed_df.groupby(["scenario", "split", "controller"]):
        g_ep = df_sorted[
            (df_sorted["scenario"] == scen)
            & (df_sorted["split"] == split)
            & (df_sorted["controller"] == ctrl)
        ]
        tot_steps = float(g_ep["steps"].sum()) if "steps" in g_ep.columns else float(len(g_ep) * 240)
        tot_fails = float(g_ep["solver_fails"].sum()) if "solver_fails" in g_ep.columns else 0.0

        # Exact integer violation & planned-step sums when archived; fallback to rounded ints for legacy v1 CSVs
        if "eff_viol_steps" in g_ep.columns and "planned_steps" in g_ep.columns:
            tot_eff_v = int(g_ep["eff_viol_steps"].sum())
            tot_plan = int(g_ep["planned_steps"].sum())
        else:
            tot_plan = int(len(g_ep) * 240)
            tot_eff_v = int(sum(round(float(v) * 240.0 / 100.0) for v in g_ep["violation_rate_pct"]))

        exact_v_dec = exact_violation_pct_decimal(tot_eff_v, tot_plan)
        row: dict[str, Any] = {
            "scenario": scen,
            "split": split,
            "controller": ctrl,
            "n_seeds": int(len(g_seed)),
            "n_episodes_total": int(len(g_ep)),
            "total_eff_viol_steps": int(tot_eff_v),
            "total_planned_steps": int(tot_plan),
            "is_safe_le_2pct_exact": bool(is_safe_exact_int(tot_eff_v, tot_plan)),
            "violation_rate_pct_exact": float(exact_v_dec),
            "violation_rate_pct_round1": str(decimal_round_half_up(exact_v_dec, 1)),
            "violation_rate_pct_round2": str(decimal_round_half_up(exact_v_dec, 2)),
            "violation_rate_pct_es95": es95_upper(g_ep["violation_rate_pct"].dropna().to_numpy(dtype=np.float64)),
            "net_profit_eur_es05": es05_lower(g_ep["net_profit_eur"].dropna().to_numpy(dtype=np.float64)),
            "step_weighted_solver_fail_pct": 100.0 * tot_fails / max(tot_steps, 1.0),
        }
        for col in cols:
            s_vals = g_seed[col].dropna().to_numpy(dtype=np.float64)
            e_vals = g_ep[col].dropna().to_numpy(dtype=np.float64)
            if len(s_vals):
                row[f"{col}_mean"] = float(decimal_mean(s_vals.tolist()))
            else:
                row[f"{col}_mean"] = float("nan")
            # Deterministic controllers (n_seeds == 1) use NaN -> JSON null
            row[f"{col}_seed_std"] = float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else float("nan")
            if len(s_vals):
                q25_s, med_s, q75_s = np.percentile(s_vals, [25, 50, 75])
                row[f"{col}_seed_median"] = float(med_s)
                row[f"{col}_seed_iqr"] = float(q75_s - q25_s)
            row[f"{col}_ep_std"] = float(np.std(e_vals, ddof=1)) if len(e_vals) > 1 else float("nan")
            if len(e_vals):
                q25_e, med_e, q75_e = np.percentile(e_vals, [25, 50, 75])
                row[f"{col}_ep_median"] = float(med_e)
                row[f"{col}_ep_iqr"] = float(q75_e - q25_e)
        rows.append(row)

    out = pd.DataFrame(rows)
    return out.sort_values(["scenario", "split", "controller"]).reset_index(drop=True)
