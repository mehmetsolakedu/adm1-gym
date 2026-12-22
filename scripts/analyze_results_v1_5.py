#!/usr/bin/env python3
"""Merge shard CSVs and compute exact v1.5 statistical summary (integer safety, Decimal, ES95/05, crossed bootstrap)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from adm1_gym.evaluation.metrics import (
    aggregate_benchmark_table,
    holm_bonferroni,
    two_way_crossed_bootstrap,
)


def _pairwise_crossed(
    df: pd.DataFrame,
    scenario: str,
    split: str,
    metric: str,
    a_spec: tuple[str, str],
    b_spec: tuple[str, str],
    n_boot: int = 20_000,
    seed: int = 2026,
) -> dict[str, Any] | None:
    """Compute exact two-way crossed cluster bootstrap for (ctrl_a, budget_a) minus (ctrl_b, budget_b)."""
    sub = df[(df["scenario"] == scenario) & (df["split"] == split)]
    ga = sub[(sub["controller"] == a_spec[0]) & (sub["budget_tag"] == a_spec[1])]
    gb = sub[(sub["controller"] == b_spec[0]) & (sub["budget_tag"] == b_spec[1])]
    if len(ga) == 0 or len(gb) == 0:
        return None

    use_exact_int_viol = (
        metric == "violation_rate_pct"
        and "eff_viol_steps" in ga.columns
        and "planned_steps" in ga.columns
        and int(ga["planned_steps"].nunique()) == 1
        and int(gb["planned_steps"].nunique()) == 1
        and int(ga["planned_steps"].iloc[0]) == int(gb["planned_steps"].iloc[0])
    )
    val_col = "eff_viol_steps" if use_exact_int_viol else metric
    dtype = np.int64 if use_exact_int_viol else np.float64
    scale = (100.0 / float(ga["planned_steps"].iloc[0])) if use_exact_int_viol else 1.0

    piv_a = ga.pivot(index="seed", columns="episode_seed", values=val_col).sort_index().sort_index(axis=1)
    piv_b = gb.pivot(index="seed", columns="episode_seed", values=val_col).sort_index().sort_index(axis=1)
    common_eps = piv_a.columns.intersection(piv_b.columns)
    if len(common_eps) == 0:
        return None
    piv_a = piv_a[common_eps]
    piv_b = piv_b[common_eps]

    if len(piv_a) == len(piv_b) and list(piv_a.index) == list(piv_b.index):
        diff = piv_a.to_numpy(dtype=dtype) - piv_b.to_numpy(dtype=dtype)
        mode = "rl_vs_rl_paired_seeds"
    elif len(piv_b) == 1:
        diff = piv_a.to_numpy(dtype=dtype) - piv_b.to_numpy(dtype=dtype)[0:1, :]
        mode = "rl_vs_det"
    elif len(piv_a) == 1:
        diff = piv_a.to_numpy(dtype=dtype)[0:1, :] - piv_b.to_numpy(dtype=dtype)
        mode = "det_vs_rl"
    else:
        return None

    res = two_way_crossed_bootstrap(diff, n_boot=n_boot, seed=seed, scale=scale)
    return {
        "scenario": scenario,
        "split": split,
        "metric": metric,
        "a": f"{a_spec[0]}@{a_spec[1]}",
        "b": f"{b_spec[0]}@{b_spec[1]}",
        "mode": mode,
        **res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze merged ADM1-Gym v1.5 results")
    parser.add_argument("--results-dir", type=str, default="results_v1_5")
    parser.add_argument("--glob", type=str, default="episodes_*.csv")
    parser.add_argument("--n-boot", type=int, default=20_000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    res_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else (root / args.results_dir)
    csvs = sorted(p for p in res_dir.glob(args.glob) if "preflight" not in p.name and p.name != "benchmark_episodes_v1_5.csv")
    if not csvs:
        raise FileNotFoundError(f"No shard episode CSVs matching {args.glob!r} in {res_dir}")

    dfs = [pd.read_csv(p) for p in csvs]
    ep_df = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(subset=["scenario", "split", "budget_tag", "controller", "seed", "episode_seed"])
        .sort_values(["scenario", "split", "budget_tag", "controller", "seed", "episode_seed"])
        .reset_index(drop=True)
    )
    ep_df.to_csv(res_dir / "benchmark_episodes_v1_5.csv", index=False)

    # Combine controller + budget_tag for clean aggregation
    ep_view = ep_df.copy()
    ep_view["controller"] = np.where(
        ep_view["budget_tag"] == "det",
        ep_view["controller"],
        ep_view["controller"] + "@" + ep_view["budget_tag"],
    )
    summary_df = aggregate_benchmark_table(ep_view)
    summary_df.to_csv(res_dir / "benchmark_summary_v1_5.csv", index=False)
    (res_dir / "benchmark_summary_v1_5.json").write_text(summary_df.to_json(orient="records", indent=2))

    # Pairwise two-way crossed bootstrap families on eval_ood_v15_final (and eval_ood if present)
    comparisons: list[dict[str, Any]] = []
    for sp in ("eval_ood_v15_final", "eval_ood", "eval_id"):
        if sp not in set(ep_df["split"]):
            continue
        # Family 1: Budget effect (200k vs 48k) per scenario & algo
        fam_budget: list[dict[str, Any]] = []
        for scen in sorted(ep_df["scenario"].unique()):
            for algo in ("PPO", "PPO-Lag", "PPO-Lag-FixCost", "SAC", "SAC-Shield"):
                for metric in ("net_profit_eur", "violation_rate_pct"):
                    r = _pairwise_crossed(ep_df, scen, sp, metric, (algo, "200k"), (algo, "48k"), n_boot=args.n_boot)
                    if r is not None:
                        r["family"] = f"{sp}:budget_200k_vs_48k:{metric}"
                        fam_budget.append(r)
        # Family 2: PPO-Lag cost-accounting ablation (FixCost vs v1)
        fam_cost: list[dict[str, Any]] = []
        for scen in sorted(ep_df["scenario"].unique()):
            for btag in ("48k", "200k"):
                for metric in ("net_profit_eur", "violation_rate_pct"):
                    r = _pairwise_crossed(
                        ep_df, scen, sp, metric, ("PPO-Lag-FixCost", btag), ("PPO-Lag", btag), n_boot=args.n_boot
                    )
                    if r is not None:
                        r["family"] = f"{sp}:ppo_lag_cost_ablation:{metric}"
                        fam_cost.append(r)
        # Family 3: RL (200k) vs PI (det)
        fam_vs_pi: list[dict[str, Any]] = []
        for scen in sorted(ep_df["scenario"].unique()):
            for algo in ("SAC-Shield", "PPO-Lag", "PPO-Lag-FixCost", "SAC"):
                for metric in ("net_profit_eur", "violation_rate_pct"):
                    r = _pairwise_crossed(ep_df, scen, sp, metric, (algo, "200k"), ("PI", "det"), n_boot=args.n_boot)
                    if r is not None:
                        r["family"] = f"{sp}:rl_200k_vs_pi:{metric}"
                        fam_vs_pi.append(r)
        # Family 3b: Safe-RL (200k) vs MPC (P02, det)
        fam_vs_mpc: list[dict[str, Any]] = []
        for scen in sorted(ep_df["scenario"].unique()):
            for algo in ("SAC-Shield", "PPO-Lag", "PPO-Lag-FixCost"):
                for metric in ("net_profit_eur", "violation_rate_pct"):
                    r = _pairwise_crossed(ep_df, scen, sp, metric, (algo, "200k"), ("MPC", "det"), n_boot=args.n_boot)
                    if r is not None:
                        r["family"] = f"{sp}:safe_rl_200k_vs_mpc:{metric}"
                        fam_vs_mpc.append(r)
        # Family 4: DelayedVFA memory architectures vs MLP 200k
        fam_mem: list[dict[str, Any]] = []
        if "DelayedVFA-v0" in set(ep_df["scenario"]):
            for mem_ctrl, base_ctrl in (
                ("SAC-Shield-FS11", "SAC-Shield"),
                ("SAC-Shield-FS20", "SAC-Shield"),
                ("PPO-Lag-FS11", "PPO-Lag"),
                ("PPO-Lag-FS20", "PPO-Lag"),
                ("RecurrentPPO", "PPO"),
            ):
                for metric in ("net_profit_eur", "violation_rate_pct"):
                    r = _pairwise_crossed(
                        ep_df, "DelayedVFA-v0", sp, metric, (mem_ctrl, "200k"), (base_ctrl, "200k"), n_boot=args.n_boot
                    )
                    if r is not None:
                        r["family"] = f"{sp}:delayedvfa_memory:{metric}"
                        fam_mem.append(r)

        for fam in (fam_budget, fam_cost, fam_vs_pi, fam_vs_mpc, fam_mem):
            by_fam: dict[str, list[dict[str, Any]]] = {}
            for item in fam:
                by_fam.setdefault(item["family"], []).append(item)
            for fname, items in by_fam.items():
                adj = holm_bonferroni([it["p_two_sided"] for it in items])
                for it, p_adj in zip(items, adj):
                    it["p_holm"] = float(p_adj)
                    comparisons.append(it)

    (res_dir / "crossed_bootstrap_v1_5.json").write_text(json.dumps(comparisons, indent=2))

    # Write concise human-readable Markdown report
    lines = [
        "# ADM1-Gym v1.5 (`v0.2.0`) Benchmark Analysis Report",
        "",
        f"- Merged shard files: `{len(csvs)}` (`{len(ep_df):,}` unique episode rows)",
        f"- Global solver failures: `{int(ep_df['solver_fails'].sum())}/{int(ep_df['steps'].sum()):,}` steps",
        "",
    ]
    for sp in ("eval_ood_v15_final", "eval_ood", "eval_id"):
        sub = summary_df[summary_df["split"] == sp]
        if len(sub) == 0:
            continue
        lines.append(f"## Split: `{sp}`")
        for scen in sorted(sub["scenario"].unique()):
            lines.append(f"\n### {scen}")
            lines.append("| Controller | n_seeds | Profit Mean (k€) ± SeedSD | Profit ES05 (k€) | Viol Exact (%) | Safe ≤2% (Int) | Viol ES95 (%) | Crash (%) |")
            lines.append("|---|---:|---:|---:|---:|:---:|---:|---:|")
            sc_sub = sub[sub["scenario"] == scen].sort_values("controller")
            for _, r in sc_sub.iterrows():
                p_m = float(r["net_profit_eur_mean"]) / 1000.0
                p_sd = float(r["net_profit_eur_seed_std"]) / 1000.0
                p_str = f"{p_m:.2f}" if np.isnan(p_sd) else f"{p_m:.2f} ± {p_sd:.2f}"
                p_es05 = float(r["net_profit_eur_es05"]) / 1000.0
                v_ex = str(r["violation_rate_pct_round2"])
                safe = "YES" if bool(r["is_safe_le_2pct_exact"]) else "NO"
                v_es95 = float(r["violation_rate_pct_es95"])
                cr = 100.0 * float(r["crashed_mean"])
                lines.append(
                    f"| {r['controller']} | {int(r['n_seeds'])} | {p_str} | {p_es05:.2f} | {v_ex} | {safe} | {v_es95:.2f} | {cr:.1f} |"
                )
        lines.append("")

    (res_dir / "analysis_report_v1_5.md").write_text("\n".join(lines))
    print(f"Merged {len(csvs)} shards ({len(ep_df)} rows) -> {res_dir / 'analysis_report_v1_5.md'}")


if __name__ == "__main__":
    main()
