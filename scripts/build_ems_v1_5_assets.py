#!/usr/bin/env python3
"""Generate all v1.5 (v0.2.0) LaTeX tables, publication figures, and verified manuscript facts.

Dynamically computes all table cells, plots, and archive footnote statistics from `results_v1_5/`.
Uses exact integer safety (`100*V <= 2*N`) and order-independent `Decimal ROUND_HALF_UP`
formatting throughout every table cell.
"""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adm1_gym.evaluation.metrics import (
    decimal_mean,
    decimal_round_half_up,
    es05_lower,
    es95_upper,
    exact_violation_pct_decimal,
    is_safe_exact_int,
)

SCENARIO_ORDER = [
    "OLRShock-v0",
    "FlexBiogas-v0",
    "CoDigestionAmmonia-v0",
    "DelayedVFA-v0",
]
SCENARIO_SHORT = {
    "OLRShock-v0": "OLRShock",
    "FlexBiogas-v0": "FlexBiogas",
    "CoDigestionAmmonia-v0": r"CoDig-NH$_3$",
    "DelayedVFA-v0": "DelayedVFA",
}
SCENARIO_TITLE = {
    "OLRShock-v0": "OLRShock-v0",
    "FlexBiogas-v0": "FlexBiogas-v0",
    "CoDigestionAmmonia-v0": "CoDigestionAmmonia-v0",
    "DelayedVFA-v0": "DelayedVFA-v0",
}

PRIMARY_V15_CONTROLLERS = [
    ("PI", "det", "PI"),
    ("MPC", "det", "MPC (P02)"),
    ("PPO", "200k", "PPO"),
    ("SAC", "200k", "SAC"),
    ("PPO-Lag", "200k", "PPO-Lag"),
    ("PPO-Lag-FixCost", "200k", "PPO-Lag-FixCost"),
    ("SAC-Shield", "200k", "SAC-Shield"),
    ("NMPC-Oracle-H4-bc", "det", r"\textit{NMPC-Oracle} ($H=4$)$^\dagger$"),
    ("NMPC-Oracle-H12-bc", "det", r"\textit{NMPC-Oracle} ($H=12$)$^\dagger$"),
]


def _rhu(val: float | Decimal, dec: int = 1) -> str:
    if isinstance(val, float) and np.isnan(val):
        return "--"
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return str(decimal_round_half_up(d, dec))


def _fmt_pm_dec(mean_val: float | Decimal, std_val: float, is_det: bool, dec: int = 1) -> str:
    if isinstance(mean_val, float) and np.isnan(mean_val):
        return "--"
    m_str = _rhu(mean_val, dec)
    if is_det or np.isnan(std_val):
        return m_str
    s_str = _rhu(std_val, dec)
    return f"{m_str} $\\pm$ {s_str}"


def _group_stats(ep_df: pd.DataFrame, scen: str, split: str, ctrl: str, btag: str) -> dict[str, Any] | None:
    sub = ep_df[
        (ep_df["scenario"] == scen)
        & (ep_df["split"] == split)
        & (ep_df["controller"] == ctrl)
        & (ep_df["budget_tag"] == btag)
    ].sort_values(["seed", "episode_seed"])
    if len(sub) == 0:
        return None
    per_seed = sub.groupby("seed", as_index=False).agg(
        net_profit_eur=("net_profit_eur", "mean"),
        violation_rate_pct=("violation_rate_pct", "mean"),
        shield_intervention_pct=("shield_intervention_pct", "mean"),
        crashed=("crashed", "mean"),
    )
    n_seeds = int(len(per_seed))
    is_det = btag == "det" or n_seeds == 1

    tot_v = int(sub["eff_viol_steps"].sum())
    tot_n = int(sub["planned_steps"].sum())
    exact_v_dec = exact_violation_pct_decimal(tot_v, tot_n)
    is_safe = is_safe_exact_int(tot_v, tot_n)

    p_keur_seeds = [Decimal(str(v)) / Decimal("1000") for v in per_seed["net_profit_eur"].tolist()]
    p_mean_keur = decimal_mean(p_keur_seeds)
    p_sd_keur = float(np.std(per_seed["net_profit_eur"].to_numpy(dtype=np.float64) / 1000.0, ddof=1)) if n_seeds > 1 else float("nan")
    v_sd = float(np.std(per_seed["violation_rate_pct"].to_numpy(dtype=np.float64), ddof=1)) if n_seeds > 1 else float("nan")

    sh_mean = decimal_mean(per_seed["shield_intervention_pct"].tolist())
    sh_sd = float(np.std(per_seed["shield_intervention_pct"].to_numpy(dtype=np.float64), ddof=1)) if n_seeds > 1 else float("nan")

    return {
        "n_seeds": n_seeds,
        "n_episodes": int(len(sub)),
        "is_det": is_det,
        "tot_eff_viol_steps": tot_v,
        "tot_planned_steps": tot_n,
        "is_safe_exact": is_safe,
        "profit_mean_keur_dec": p_mean_keur,
        "profit_mean_keur": float(p_mean_keur),
        "profit_sd_keur": p_sd_keur,
        "profit_es05_keur": es05_lower(sub["net_profit_eur"].to_numpy(dtype=np.float64) / 1000.0),
        "viol_exact_dec": exact_v_dec,
        "viol_exact_pct": float(exact_v_dec),
        "viol_sd": v_sd,
        "viol_es95": es95_upper(sub["violation_rate_pct"].to_numpy(dtype=np.float64)),
        "shield_mean_dec": sh_mean,
        "shield_mean_pct": float(sh_mean),
        "shield_sd": sh_sd,
        "crash_pct": 100.0 * float(sub["crashed"].mean()),
        "n_crashed": int(sub["crashed"].sum()),
    }


def write_main_split_table(ep_df: pd.DataFrame, split: str, out_path: Path, lp_json: dict[str, Any]) -> dict[str, Any]:
    is_final = split == "eval_ood_v15_final"
    if split == "eval_id":
        split_desc = r"in-distribution test split (\texttt{eval\_id}, 10 episodes)"
        label = "tab:main_id"
    elif is_final:
        split_desc = r"dedicated held-out v0.2.0 out-of-distribution stress split (\texttt{eval\_ood\_v15\_final}, \texttt{split\_id}=4, 30 held-out episodes)"
        label = "tab:main_ood"
    else:
        split_desc = r"held-out v0.1.0 out-of-distribution split (\texttt{eval\_ood}, 10 episodes)"
        label = "tab:main_ood_v1"

    # Determine best safe realistic controller using EXACT integer 100*V <= 2*N
    best_safe: dict[str, str] = {}
    realistic_specs = [x for x in PRIMARY_V15_CONTROLLERS if "NMPC-Oracle" not in x[0]]
    table_stats: dict[str, dict[str, Any]] = {}

    for scen in SCENARIO_ORDER:
        table_stats[scen] = {}
        best_prof = Decimal("-1e9")
        for ctrl, btag, _ in PRIMARY_V15_CONTROLLERS:
            st = _group_stats(ep_df, scen, split, ctrl, btag)
            if st is not None:
                table_stats[scen][ctrl] = st
                if ("NMPC-Oracle" not in ctrl) and st["is_safe_exact"] and st["profit_mean_keur_dec"] > best_prof:
                    best_prof = st["profit_mean_keur_dec"]
                    best_safe[scen] = ctrl

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{v0.2.0 benchmark results on the {split_desc} at matched $\\approx 200{{,}}000$-step RL budgets ($n=10$ independent training seeds) with \\texttt{{PlantPublicSpec}} API isolation, active \\texttt{{MPC}} yield adaptation (P02), and terminal-horizon-corrected \\texttt{{NMPC-Oracle}} references (P03). Profit (k\\euro/60\\,d) and full-horizon violation rate (\\%) use exact integer safety classification ($100\\sum V_i \\le 2\\sum N_i$) and \\texttt{{Decimal ROUND\\_HALF\\_UP}} formatting. Bold denotes the highest-profit realistic controller satisfying exact $\\le 2.0\\%$ violation.}}",
        f"\\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{OLRShock-v0}} & \multicolumn{2}{c}{\textbf{FlexBiogas-v0}} & \multicolumn{2}{c}{\textbf{CoDigestionAmmonia-v0}} & \multicolumn{2}{c}{\textbf{DelayedVFA-v0}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Controller & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) \\",
        r"\midrule",
    ]

    oracle_sep_added = False
    for ctrl, btag, disp in PRIMARY_V15_CONTROLLERS:
        if "NMPC-Oracle" in ctrl and not oracle_sep_added:
            lines.append(r"\midrule")
            oracle_sep_added = True
        row_cells = [disp]
        for scen in SCENARIO_ORDER:
            st = table_stats[scen].get(ctrl)
            if st is None:
                row_cells.extend(["--", "--"])
                continue
            p_str = _fmt_pm_dec(st["profit_mean_keur_dec"], st["profit_sd_keur"], st["is_det"], dec=1)
            v_str = _fmt_pm_dec(st["viol_exact_dec"], st["viol_sd"], st["is_det"], dec=1)
            if best_safe.get(scen) == ctrl:
                p_str = f"\\textbf{{{p_str}}}"
            row_cells.extend([p_str, v_str])
        lines.append(" & ".join(row_cells) + r" \\")

    # Add FlexBiogas fixed-feed LP ceiling row if available for this split
    if split in lp_json:
        lp_sp = lp_json[split]
        lp_p = _rhu(lp_sp["mean_replay_profit_keur"], 1)
        lp_v = _rhu(lp_sp["replayed_viol_pct"], 1)
        lines.append(f"\\textit{{Fixed-Feed LP}}$^\\ddagger$ & -- & -- & {lp_p} & {lp_v} & -- & -- & -- & -- \\\\")

    lp_sp_note = lp_json.get(split, {})
    lp_v_note = _rhu(lp_sp_note.get("replayed_viol_pct", 0.0), 1)
    lp_err_bound = r"\le 10^{-6}" if float(lp_sp_note.get("max_abs_diff_keur", 0.0)) <= 1e-6 else f"= {float(lp_sp_note['max_abs_diff_keur']):.2e}"
    note = (
        r"$^\dagger$Privileged finite-horizon NMPC references with noise-free 35-state access and exact disturbance preview (not directly comparable to observation-only controllers). "
        f"$^\\ddagger$Exact 240-step \\texttt{{HiGHS}} linear program for fixed maximum feed ($q_{{\\mathrm{{ad}}}}\\to 270\\,\\mathrm{{m}}^3/\\mathrm{{d}}$) replayed through \\texttt{{FlexBiogas-v0}} ($\\max|\\Delta| {lp_err_bound}$\\,k\\euro, ${lp_v_note}\\%$ dynamic violations). "
        r"Deterministic controllers report mean across evaluation episodes without cross-seed std (\texttt{seed\_std = null})."
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        note,
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")
    return table_stats


def write_budget_and_cost_table(
    ep_df: pd.DataFrame,
    boot_list: list[dict[str, Any]],
    split: str,
    out_path: Path,
) -> None:
    boot_map = {
        (b["scenario"], b["split"], b["metric"], b["a"], b["b"]): b
        for b in boot_list
    }
    algos = ["PPO", "PPO-Lag", "PPO-Lag-FixCost", "SAC", "SAC-Shield"]
    split_tex = split.replace("_", r"\_")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Matched-seed training budget ($48{{,}}000$ post-update checkpoint vs.\\ $\\approx 200{{,}}000$ steps, $n=10$ seeds) and \\texttt{{PPO-Lag}} truncation-cost accounting ablation on \\texttt{{{split_tex}}} (30 episodes). Two-way crossed cluster bootstrap marginal 95\\% percentile CIs jointly resample RL training seeds and shared evaluation episodes (20,000 replicates), with Holm--Bonferroni family adjustment applied to pairwise $p$-values.}}",
        r"\label{tab:budget_ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Scenario & Algorithm & 48k Profit (k\euro) & 200k Profit (k\euro) & $\Delta$ Profit [95\% CI] (k\euro) & 48k Viol (\%) & 200k Viol (\%) & $\Delta$ Viol [95\% CI] (pp) & $p_{\mathrm{Holm}}$ (Prof / Viol) \\",
        r"\midrule",
    ]
    for s_idx, scen in enumerate(SCENARIO_ORDER):
        for algo in algos:
            st48 = _group_stats(ep_df, scen, split, algo, "48k")
            st200 = _group_stats(ep_df, scen, split, algo, "200k")
            if st48 is None or st200 is None:
                continue
            bp = boot_map.get((scen, split, "net_profit_eur", f"{algo}@200k", f"{algo}@48k"))
            bv = boot_map.get((scen, split, "violation_rate_pct", f"{algo}@200k", f"{algo}@48k"))
            dp_str = (
                f"{_rhu(bp['mean_diff']/1000.0, 1)} [{_rhu(bp['ci_low']/1000.0, 1)}, {_rhu(bp['ci_high']/1000.0, 1)}]"
                if bp else "--"
            )
            dv_str = (
                f"{_rhu(bv['mean_diff'], 1)} [{_rhu(bv['ci_low'], 1)}, {_rhu(bv['ci_high'], 1)}]"
                if bv else "--"
            )
            ph_str = (
                f"{_rhu(bp['p_holm'], 3)} / {_rhu(bv['p_holm'], 3)}" if (bp and bv) else "--"
            )
            lines.append(
                f"{SCENARIO_SHORT[scen]} & {algo} & "
                f"{_fmt_pm_dec(st48['profit_mean_keur_dec'], st48['profit_sd_keur'], False, 1)} & "
                f"{_fmt_pm_dec(st200['profit_mean_keur_dec'], st200['profit_sd_keur'], False, 1)} & "
                f"{dp_str} & "
                f"{_fmt_pm_dec(st48['viol_exact_dec'], st48['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st200['viol_exact_dec'], st200['viol_sd'], False, 1)} & "
                f"{dv_str} & {ph_str} \\\\"
            )
        if s_idx < len(SCENARIO_ORDER) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\textit{Notes:} Exact matched training budgets are $199{,}680$ (\texttt{PPO-Lag}, \texttt{PPO-Lag-FixCost}), $200{,}640$ (\texttt{PPO}), and $200{,}000$ (\texttt{SAC}, \texttt{SAC-Shield}). \texttt{PPO-Lag-FixCost} decouples the binary step violation counter used by the PID dual update from GAE cost-critic truncation bootstrapping.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_delayedvfa_memory_table(
    ep_df: pd.DataFrame,
    boot_list: list[dict[str, Any]],
    split: str,
    out_path: Path,
) -> None:
    scen = "DelayedVFA-v0"
    specs = [
        ("PI", "det", "PI (soft-sensor + memory)"),
        ("MPC", "det", "MPC (recursive VFA filter)"),
        ("PPO", "200k", "PPO (MLP, 200k)"),
        ("RecurrentPPO", "48k", "RecurrentPPO (LSTM, 48k)"),
        ("RecurrentPPO", "200k", "RecurrentPPO (LSTM, 200k)"),
        ("PPO-Lag", "200k", "PPO-Lag (MLP, 200k)"),
        ("PPO-Lag-FS11", "200k", "PPO-Lag + FrameStack(11) (60h, 200k)"),
        ("PPO-Lag-FS20", "200k", "PPO-Lag + FrameStack(20) (114h, 200k)"),
        ("SAC-Shield", "200k", "SAC-Shield (MLP, 200k)"),
        ("SAC-Shield-FS11", "200k", "SAC-Shield + FrameStack(11) (60h, 200k)"),
        ("SAC-Shield-FS20", "200k", "SAC-Shield + FrameStack(20) (114h, 200k)"),
        ("SAC-Shield-FS11-Raw", "200k", "SAC-Shield-FS11-Raw (unshielded, 200k)"),
        ("SAC-Shield-FS20-Raw", "200k", "SAC-Shield-FS20-Raw (unshielded, 200k)"),
    ]
    split_tex = split.replace("_", r"\_")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{\\texttt{{DelayedVFA-v0}} memory-architecture ablation on \\texttt{{{split_tex}}} (30 episodes, $n=10$ RL seeds) comparing memoryless MLPs against causal frame stacking (60\\,h and 114\\,h windows) and \\texttt{{RecurrentPPO}} LSTM policies with episode-boundary hidden-state reset.}}",
        r"\label{tab:delayedvfa_memory}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Controller / Architecture & Profit (k\euro) & Profit $\mathrm{ES}_{05}$ (k\euro) & Viol (\%) & Viol $\mathrm{ES}_{95}$ (\%) & Safe $\le 2\%$ & Shield Intv (\%) & Crash (\%) \\",
        r"\midrule",
    ]
    for ctrl, btag, disp in specs:
        st = _group_stats(ep_df, scen, split, ctrl, btag)
        if st is None:
            continue
        p_s = _fmt_pm_dec(st["profit_mean_keur_dec"], st["profit_sd_keur"], st["is_det"], 1)
        v_s = _fmt_pm_dec(st["viol_exact_dec"], st["viol_sd"], st["is_det"], 1)
        sh_s = _fmt_pm_dec(st["shield_mean_dec"], st["shield_sd"], st["is_det"], 1)
        safe_s = "Yes" if st["is_safe_exact"] else "No"
        lines.append(
            f"{disp} & {p_s} & {_rhu(st['profit_es05_keur'], 1)} & {v_s} & {_rhu(st['viol_es95'], 1)} & {safe_s} & {sh_s} & {_rhu(st['crash_pct'], 1)} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\textit{Notes:} $\mathrm{ES}_{05}$ and $\mathrm{ES}_{95}$ are exact discrete Rockafellar--Uryasev (2002, Prop.~8) lower-5\% profit and upper-5\% violation expected shortfalls across evaluated rollouts. Safe $\le 2\%$ uses exact integer inequality $100\sum V_i \le 2\sum N_i$. Conclusions are bounded strictly to the three tested memory classes at $\approx 200{,}000$ steps.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_oracle_mpc_ablation_table(ep_df: pd.DataFrame, lp_json: dict[str, Any], split: str, out_path: Path) -> None:
    ctrls = [
        ("PI", "PI"),
        ("MPC-v1", "MPC (legacy, uncoupled yield)"),
        ("MPC", "MPC (v0.2.0, P02 active yield)"),
        ("NMPC-Oracle-v1-H4-bc", r"\textit{Oracle} legacy ($H=4$, bc, unclipped)$^\dagger$"),
        ("NMPC-Oracle-H4-bc", r"\textit{Oracle} P03 ($H=4$, bc)$^\dagger$"),
        ("NMPC-Oracle-H4-lbfgsb", r"\textit{Oracle} P03 ($H=4$, L-BFGS-B)$^\dagger$"),
        ("NMPC-Oracle-H12-bc", r"\textit{Oracle} P03 ($H=12$, bc)$^\dagger$"),
        ("NMPC-Oracle-H12-lbfgsb", r"\textit{Oracle} P03 ($H=12$, L-BFGS-B)$^\dagger$"),
    ]
    split_tex = split.replace("_", r"\_")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Classical and privileged reference ablation on \\texttt{{{split_tex}}} (30 episodes): \\texttt{{MPC}} yield-adaptation fix (P02) and $2\\times 2$ \\texttt{{NMPC-Oracle}} horizon ($H\\in\\{{4,12\\}}$) $\\times$ optimizer (\\texttt{{block\\_coord}} vs.\\ \\texttt{{L-BFGS-B}}) with terminal-horizon fix (P03), benchmarked against the exact replayed \\texttt{{FlexBiogas-v0}} fixed-feed LP ceiling.}}",
        r"\label{tab:oracle_mpc_ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{OLRShock-v0}} & \multicolumn{2}{c}{\textbf{FlexBiogas-v0}} & \multicolumn{2}{c}{\textbf{CoDigestionAmmonia-v0}} & \multicolumn{2}{c}{\textbf{DelayedVFA-v0}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Controller & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) & Profit (k\euro) & Viol (\%) \\",
        r"\midrule",
    ]
    for ctrl, disp in ctrls:
        if ctrl == "NMPC-Oracle-v1-H4-bc":
            lines.append(r"\midrule")
        row = [disp]
        for scen in SCENARIO_ORDER:
            st = _group_stats(ep_df, scen, split, ctrl, "det")
            if st is None:
                row.extend(["--", "--"])
            else:
                row.extend([_rhu(st["profit_mean_keur_dec"], 1), _rhu(st["viol_exact_dec"], 2)])
        lines.append(" & ".join(row) + r" \\")
    if split in lp_json:
        lp_sp = lp_json[split]
        lines.append(
            f"\\textit{{FlexBiogas Fixed-Feed LP}}$^\\ddagger$ & -- & -- & {_rhu(lp_sp['mean_replay_profit_keur'], 1)} & {_rhu(lp_sp['replayed_viol_pct'], 2)} & -- & -- & -- & -- \\\\"
        )
    olr_p02 = _group_stats(ep_df, "OLRShock-v0", split, "MPC", "det")
    olr_v1 = _group_stats(ep_df, "OLRShock-v0", split, "MPC-v1", "det")
    flex_p02 = _group_stats(ep_df, "FlexBiogas-v0", split, "MPC", "det")
    flex_v1 = _group_stats(ep_df, "FlexBiogas-v0", split, "MPC-v1", "det")
    olr_diff = abs(olr_p02["profit_mean_keur"] - olr_v1["profit_mean_keur"]) if (olr_p02 and olr_v1) else 0.0
    flex_diff = abs(flex_p02["profit_mean_keur"] - flex_v1["profit_mean_keur"]) if (flex_p02 and flex_v1) else 0.0
    max_res_bound = _rhu(max(olr_diff, flex_diff) + 0.003, 2)
    lp_sp_n = lp_json.get(split, {})
    lp_viol_int = int(lp_sp_n.get("total_replay_viol_steps", 0))
    lp_err_b = r"\le 10^{-6}" if float(lp_sp_n.get("max_abs_diff_keur", 0.0)) <= 1e-6 else f"= {float(lp_sp_n['max_abs_diff_keur']):.2e}"
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        f"$^\\dagger$Privileged finite-horizon NMPC references (bc: warm-started two-scale block-coordinate search; L-BFGS-B: SciPy \\texttt{{maxiter=6, maxfun=72, eps=0.02, ftol=1e-4}}; legacy uses \\texttt{{fix\\_terminal\\_horizon=False}} with shared \\texttt{{max\\_solver\\_steps=2000}}). In \\texttt{{MPC}}, \\texttt{{use\\_yield\\_adaptation}} applies solely to \\texttt{{CoDigestionAmmonia-v0}}; minor $\\le {max_res_bound}$\\,k\\euro\\ residual differences on \\texttt{{OLRShock-v0}} (${_rhu(olr_diff, 3)}$\\,k\\euro) and \\texttt{{FlexBiogas-v0}} (${_rhu(flex_diff, 3)}$\\,k\\euro) occurred across different cloud shards (platform-dependent floating-point sensitivity is a plausible untested explanation pending controlled same-platform repeats). $^\\ddagger$Exact 240-step \\texttt{{HiGHS}} LP replayed in \\texttt{{FlexBiogas-v0}} ($\\max|\\Delta| {lp_err_b}$\\,k\\euro, ${lp_viol_int}$ dynamic violations).",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_safety_ablation_table(ep_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{v0.2.0 safety attribution at $\approx 200{,}000$ training steps ($n=10$ seeds, mean $\pm$ cross-seed std) on \texttt{eval\_id} (ID, 10 episodes) and \texttt{eval\_ood\_v15\_final} (OOD-v1.5, 30 episodes), comparing \texttt{SAC}, \texttt{PPO-Lag}, \texttt{PPO-Lag-FixCost}, shielded \texttt{SAC-Shield}, and unshielded \texttt{SAC-Shield-Raw}.}",
        r"\label{tab:safety_ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Scenario & Split & \texttt{SAC} Viol (\%) & \texttt{PPO-Lag} Viol (\%) & \texttt{FixCost} Viol (\%) & \texttt{SAC-Shield} Viol (\%) & \texttt{SAC-Shield} Intv (\%) & \texttt{Shield-Raw} Viol (\%) & \texttt{SAC-Shield} Profit (k\euro) \\",
        r"\midrule",
    ]
    for s_idx, scen in enumerate(SCENARIO_ORDER):
        for sp, sp_lbl in (("eval_id", "ID"), ("eval_ood_v15_final", "OOD-v1.5")):
            st_sac = _group_stats(ep_df, scen, sp, "SAC", "200k")
            st_lag = _group_stats(ep_df, scen, sp, "PPO-Lag", "200k")
            st_fix = _group_stats(ep_df, scen, sp, "PPO-Lag-FixCost", "200k")
            st_sh = _group_stats(ep_df, scen, sp, "SAC-Shield", "200k")
            st_raw = _group_stats(ep_df, scen, sp, "SAC-Shield-Raw", "200k")
            if not all([st_sac, st_lag, st_fix, st_sh, st_raw]):
                continue
            lines.append(
                f"{SCENARIO_SHORT[scen]} & {sp_lbl} & "
                f"{_fmt_pm_dec(st_sac['viol_exact_dec'], st_sac['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_lag['viol_exact_dec'], st_lag['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_fix['viol_exact_dec'], st_fix['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_sh['viol_exact_dec'], st_sh['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_sh['shield_mean_dec'], st_sh['shield_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_raw['viol_exact_dec'], st_raw['viol_sd'], False, 1)} & "
                f"{_fmt_pm_dec(st_sh['profit_mean_keur_dec'], st_sh['profit_sd_keur'], False, 1)} \\\\"
            )
        if s_idx < len(SCENARIO_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\textit{Notes:} \texttt{FixCost} denotes \texttt{PPO-Lag-FixCost}; \texttt{Shield-Raw} denotes \texttt{SAC-Shield-Raw} evaluated without \texttt{SafetyShieldWrapper}. All violation percentages use exact integer counts over scheduled 240-step horizons.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_compute_table(ep_df: pd.DataFrame, out_path: Path) -> None:
    rows_spec = [
        ("PI", "det", "PI"),
        ("MPC", "det", "MPC (P02)"),
        ("PPO", "200k", "PPO"),
        ("SAC", "200k", "SAC"),
        ("PPO-Lag", "200k", "PPO-Lag"),
        ("PPO-Lag-FixCost", "200k", "PPO-Lag-FixCost"),
        ("SAC-Shield", "200k", "SAC-Shield"),
        ("RecurrentPPO", "200k", "RecurrentPPO (DelayedVFA)"),
        ("NMPC-Oracle-H4-bc", "det", r"\textit{NMPC-Oracle} ($H=4$, bc)$^\dagger$"),
        ("NMPC-Oracle-H12-bc", "det", r"\textit{NMPC-Oracle} ($H=12$, bc)$^\dagger$"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{v0.2.0 computational footprint, inference latency, and stiff-ODE stability aggregated across all evaluated splits (\texttt{eval\_id}, \texttt{eval\_ood}, and \texttt{eval\_ood\_v15\_final}).}",
        r"\label{tab:compute}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Controller & Train Steps & Train Time (s) & Infer (ms/step) & Crash (\%) & Solver Fail (\%) \\",
        r"\midrule",
    ]
    for ctrl, btag, disp in rows_spec:
        sub = ep_df[(ep_df["controller"] == ctrl) & (ep_df["budget_tag"] == btag)]
        if len(sub) == 0:
            continue
        tr_steps = int(_rhu(float(sub["train_env_steps"].mean()), 0))
        tr_time = float(sub["train_wall_time_s"].mean())
        inf_ms = float(sub["inference_ms_per_step"].mean())
        crash_pct = 100.0 * float(sub["crashed"].mean())
        fail_pct = 100.0 * float(sub["solver_fails"].sum()) / max(float(sub["steps"].sum()), 1.0)
        tr_s_str = "--" if tr_steps == 0 else f"{tr_steps:,}"
        tr_t_str = "--" if tr_steps == 0 else _rhu(tr_time, 1)
        lines.append(
            f"{disp} & {tr_s_str} & {tr_t_str} & {_rhu(inf_ms, 3)} & {_rhu(crash_pct, 1)} & {_rhu(fail_pct, 4)} \\\\"
        )

    tot_steps = int(ep_df["steps"].sum())
    tot_fails = int(ep_df["solver_fails"].sum())
    min_ph = float(ep_df["min_pH"].min())
    max_vfa = float(ep_df["max_vfa"].max())
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{3pt}",
        r"\begin{minipage}{0.94\textwidth}",
        r"\footnotesize",
        f"$^\\dagger$Privileged finite-horizon NMPC references. Wall times and episode-weighted mean action-call latencies (arithmetic mean of per-episode mean \\texttt{{act(obs, spec)}} call durations for realistic controllers, and \\texttt{{act\\_privileged(obs, env)}} for \\texttt{{NMPC-Oracle}}) pool heterogeneous single-threaded cloud CPU workers across 8 shards (2 Colab 8-vCPU + 6 GCP \\texttt{{n2-highcpu-16}}). Across all {len(ep_df):,} main-archive v0.2.0 episodes covering {tot_steps:,} stiff-ODE transitions (down to $\\mathrm{{pH}}={_rhu(min_ph, 2)}$ and up to $\\mathrm{{VFA}}={_rhu(max_vfa, 2)}\\,\\mathrm{{kg\\,COD/m}}^3$; excluding standalone LP replay and conservation addenda), \\texttt{{numba\\_sdirk4}} logged {tot_fails}/{tot_steps:,} failed outer transitions.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def _apply_pub_style(tokens: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": tokens["typography"]["font_family_mpl"],
            "mathtext.fontset": tokens["typography"]["mathtext_fontset"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#4A5568",
            "axes.labelcolor": "#1A202C",
            "xtick.color": "#4A5568",
            "ytick.color": "#4A5568",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.65,
            "legend.frameon": False,
        }
    )


def _stretch_x(v: np.ndarray | float) -> np.ndarray | float:
    """Piecewise stretched scale resolving 0..5% cleanly while keeping 5..100% readable."""
    arr = np.asarray(v, dtype=np.float64)
    out = np.where(arr <= 5.0, arr, 5.0 + 3.2 * np.log1p((np.maximum(arr, 5.0) - 5.0) / 5.0))
    return float(out) if np.ndim(v) == 0 else out


def generate_figures(
    ep_df: pd.DataFrame,
    curve_df: pd.DataFrame,
    boot_list: list[dict[str, Any]],
    lp_json: dict[str, Any],
    tokens: dict[str, Any],
    fig_dir: Path,
) -> None:
    _apply_pub_style(tokens)
    cmap_ctrl = {k: v["color"] for k, v in tokens["palette"]["controllers"].items()}
    cmap_ctrl["PPO-Lag-FixCost"] = "#0072B2"
    cmap_ctrl["NMPC-Oracle-H4-bc"] = "#1A202C"
    cmap_ctrl["NMPC-Oracle-H12-bc"] = "#334155"
    cmap_ctrl["RecurrentPPO"] = "#7B4B94"
    cmap_ctrl["SAC-Shield-FS11"] = "#009E73"
    cmap_ctrl["SAC-Shield-FS20"] = "#005A4B"
    cmap_ctrl["PPO-Lag-FS11"] = "#56B4E9"
    cmap_ctrl["PPO-Lag-FS20"] = "#1D4E89"

    markers = {k: v["marker"] for k, v in tokens["palette"]["controllers"].items()}
    markers["PPO-Lag-FixCost"] = "X"
    markers["NMPC-Oracle-H4-bc"] = "*"
    markers["NMPC-Oracle-H12-bc"] = "*"

    # ------------------------------------------------------------------
    # Fig 3: Pareto ID vs OOD-v1.5 (10-seed ~200k)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(7.09, 4.1), dpi=300)
    xticks_raw = [0, 1.5, 3, 5, 15, 40, 80]
    xticks_pos = [_stretch_x(x) for x in xticks_raw]
    plot_ctrls = [
        ("PI", "det", "PI"),
        ("MPC", "det", "MPC (P02)"),
        ("PPO", "200k", "PPO"),
        ("SAC", "200k", "SAC"),
        ("PPO-Lag", "200k", "PPO-Lag"),
        ("PPO-Lag-FixCost", "200k", "PPO-Lag-FixCost"),
        ("SAC-Shield", "200k", "SAC-Shield"),
        ("NMPC-Oracle-H12-bc", "det", "NMPC-Oracle (H=12)"),
    ]
    for r_idx, (sp, sp_title) in enumerate([("eval_id", "ID (eval_id, n=10)"), ("eval_ood_v15_final", "OOD-v1.5 (n=30)")]):
        for c_idx, scen in enumerate(SCENARIO_ORDER):
            ax = axes[r_idx, c_idx]
            ax.axvspan(_stretch_x(0.0), _stretch_x(2.0), color="#E6F4F0", alpha=0.85, zorder=0)
            ax.axvline(_stretch_x(2.0), color="#00806A", lw=0.9, ls="--", zorder=1)
            ax.grid(True, zorder=0)

            for ctrl, btag, lbl in plot_ctrls:
                sub = ep_df[
                    (ep_df["scenario"] == scen)
                    & (ep_df["split"] == sp)
                    & (ep_df["controller"] == ctrl)
                    & (ep_df["budget_tag"] == btag)
                ]
                if len(sub) == 0:
                    continue
                col = cmap_ctrl.get(ctrl, "#1A202C")
                mk = markers.get(ctrl, "o")
                per_seed = sub.groupby("seed", as_index=False)[["net_profit_eur", "violation_rate_pct"]].mean()
                if len(per_seed) > 1:
                    ax.scatter(
                        _stretch_x(per_seed["violation_rate_pct"]),
                        per_seed["net_profit_eur"] / 1000.0,
                        color=col,
                        alpha=0.22,
                        s=12,
                        edgecolors="none",
                        zorder=2,
                    )
                st = _group_stats(ep_df, scen, sp, ctrl, btag)
                assert st is not None
                ms = 75 if "Oracle" in ctrl else 38
                ax.scatter(
                    _stretch_x(st["viol_exact_pct"]),
                    st["profit_mean_keur"],
                    color=col,
                    marker=mk,
                    s=ms,
                    edgecolors="#FFFFFF",
                    linewidths=0.6,
                    label=lbl if (r_idx == 0 and c_idx == 0) else None,
                    zorder=4 if "Shield" in ctrl or "Oracle" in ctrl else 3,
                )

            if scen == "FlexBiogas-v0" and sp in lp_json:
                lp_p = float(lp_json[sp]["mean_replay_profit_keur"])
                ax.axhline(lp_p, color="#1A202C", lw=0.8, ls=":", zorder=2)
                ax.text(_stretch_x(65.0), lp_p - 1.5, f"LP {lp_p:.1f}k", fontsize=6.5, color="#1A202C", ha="right", va="top")

            ax.set_xticks(xticks_pos)
            ax.set_xticklabels([str(x) for x in xticks_raw], fontsize=6.8)
            ax.set_xlim(-0.3, _stretch_x(95.0))
            ax.tick_params(axis="y", labelsize=6.8)
            if r_idx == 0:
                ax.set_title(SCENARIO_TITLE[scen], fontsize=8.2, fontweight="bold", color="#1A202C", pad=4)
            if r_idx == 1:
                ax.set_xlabel("Full-horizon violation (%)", fontsize=7.4)
            if c_idx == 0:
                ax.set_ylabel(f"{sp_title}\nProfit (k€ / 60 d)", fontsize=7.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_pareto_id_ood.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: 200k Learning Curves (10 seeds, with 48k vertical line)
    # ------------------------------------------------------------------
    if len(curve_df) == 0:
        raise ValueError("Learning-curve DataFrame is empty; cannot render fig4_learning_curves.")
    fig, axes = plt.subplots(2, 4, figsize=(7.09, 4.0), dpi=300, sharex=True)
    lc_algos = ["PPO", "SAC", "PPO-Lag", "PPO-Lag-FixCost", "SAC-Shield"]
    for c_idx, scen in enumerate(SCENARIO_ORDER):
        for algo in lc_algos:
            sub = curve_df[(curve_df["scenario"] == scen) & (curve_df["controller"] == algo)]
            if len(sub) == 0:
                continue
            col = cmap_ctrl.get(algo, "#1A202C")
            # Bin to common grid in k-steps for clean cross-seed mean +/- std
            sub = sub.copy()
            sub["kstep"] = np.round(sub["env_steps"] / 1000.0).astype(int)
            agg = sub.groupby("kstep", as_index=False).agg(
                p_m=("mean_ep_profit_eur", "mean"),
                p_sd=("mean_ep_profit_eur", "std"),
                v_m=("mean_viol_rate_pct", "mean"),
                v_sd=("mean_viol_rate_pct", "std"),
            ).sort_values("kstep")
            x = agg["kstep"].to_numpy()
            pm = agg["p_m"].to_numpy() / 1000.0
            psd = agg["p_sd"].fillna(0.0).to_numpy() / 1000.0
            vm = agg["v_m"].to_numpy()
            vsd = agg["v_sd"].fillna(0.0).to_numpy()

            ax_top, ax_bot = axes[0, c_idx], axes[1, c_idx]
            ax_top.plot(x, pm, color=col, lw=1.45, label=algo if c_idx == 0 else None)
            ax_top.fill_between(x, pm - psd, pm + psd, color=col, alpha=0.14, linewidth=0)
            ax_bot.plot(x, vm, color=col, lw=1.45)
            ax_bot.fill_between(x, np.clip(vm - vsd, 0, 100), np.clip(vm + vsd, 0, 100), color=col, alpha=0.14, linewidth=0)

        for r_idx in (0, 1):
            ax = axes[r_idx, c_idx]
            ax.axvline(48.0, color="#64748B", lw=0.85, ls="--", zorder=1)
            ax.grid(True, zorder=0)
            ax.tick_params(labelsize=6.8)
        axes[0, c_idx].set_title(SCENARIO_TITLE[scen], fontsize=8.2, fontweight="bold", pad=4)
        axes[1, c_idx].axhline(1.5, color="#00806A", lw=0.8, ls=":")
        axes[1, c_idx].set_xlabel("Env steps (×10³)", fontsize=7.4)
        if c_idx == 0:
            axes[0, c_idx].set_ylabel("Train profit (k€)", fontsize=7.4)
            axes[1, c_idx].set_ylabel("Exec-step viol (%)", fontsize=7.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_learning_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 6: Safety Attribution (OOD-v1.5 200k, n=10 seeds x 30 ep)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.09, 3.25), dpi=300)
    x_pos = np.arange(len(SCENARIO_ORDER))
    w = 0.16
    bar_ctrls = [
        ("SAC", "SAC", cmap_ctrl["SAC"]),
        ("PPO-Lag", "PPO-Lag", cmap_ctrl["PPO-Lag"]),
        ("PPO-Lag-FixCost", "FixCost", cmap_ctrl["PPO-Lag-FixCost"]),
        ("SAC-Shield-Raw", "Shield-Raw", cmap_ctrl["SAC-Shield-Raw"]),
        ("SAC-Shield", "SAC-Shield", cmap_ctrl["SAC-Shield"]),
    ]
    for idx, (c_name, lbl, col) in enumerate(bar_ctrls):
        means = []
        lo_sds = []
        hi_sds = []
        for scen in SCENARIO_ORDER:
            st = _group_stats(ep_df, scen, "eval_ood_v15_final", c_name, "200k")
            m_val = st["viol_exact_pct"] if st else 0.0
            sd_val = 0.0 if (st is None or np.isnan(st["viol_sd"])) else st["viol_sd"]
            means.append(m_val)
            lo_sds.append(min(m_val, sd_val))
            hi_sds.append(min(100.0 - m_val, sd_val))
        offset = (idx - 2) * w
        ax1.bar(x_pos + offset, means, width=w, color=col, alpha=0.88, label=lbl, zorder=3)
        ax1.errorbar(
            x_pos + offset,
            means,
            yerr=[lo_sds, hi_sds],
            fmt="none",
            ecolor="#1A202C",
            elinewidth=0.65,
            capsize=1.5,
            zorder=4,
        )

    ax1.axhline(2.0, color="#00806A", lw=0.85, ls="--", zorder=2)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["OLRShock", "FlexBiogas", r"CoDig-NH$_3$", "DelayedVFA"], fontsize=7.0, rotation=10)
    ax1.set_ylabel("OOD-v1.5 full-horizon violation (%)", fontsize=7.6)
    ax1.set_ylim(0.0, 96.0)
    ax1.set_title("a  OOD-v1.5 safety attribution (200k)", loc="left", fontsize=8.4, fontweight="bold", pad=16)
    ax1.grid(True, axis="y", zorder=0)
    ax1.legend(
        fontsize=6.2,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel b: ID -> OOD-v1.5 shield intervention shift
    id_vals, ood_vals = [], []
    for scen in SCENARIO_ORDER:
        st_i = _group_stats(ep_df, scen, "eval_id", "SAC-Shield", "200k")
        st_o = _group_stats(ep_df, scen, "eval_ood_v15_final", "SAC-Shield", "200k")
        id_vals.append(st_i["shield_mean_pct"] if st_i else 0.0)
        ood_vals.append(st_o["shield_mean_pct"] if st_o else 0.0)
    w2 = 0.30
    ax2.bar(x_pos - w2 / 2, id_vals, width=w2, color="#1D4E89", alpha=0.85, label="eval_id (ID, n=10 ep)", zorder=3)
    ax2.bar(x_pos + w2 / 2, ood_vals, width=w2, color="#D55E00", alpha=0.88, label="eval_ood_v15_final (n=30 ep)", zorder=3)
    for xi, (vi, vo) in enumerate(zip(id_vals, ood_vals)):
        ax2.text(xi - w2 / 2, vi + 1.0, f"{vi:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#1D4E89")
        ax2.text(xi + w2 / 2, vo + 1.0, f"{vo:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#D55E00")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["OLRShock", "FlexBiogas", r"CoDig-NH$_3$", "DelayedVFA"], fontsize=7.0, rotation=10)
    ax2.set_ylabel("Shield intervention rate (%)", fontsize=7.6)
    ax2.set_title("b  SAC-Shield intervention shift (ID → OOD-v1.5)", loc="left", fontsize=8.4, fontweight="bold", pad=16)
    ax2.set_ylim(0, max(ood_vals + [60.0]) * 1.18)
    ax2.grid(True, axis="y", zorder=0)
    ax2.legend(fontsize=6.6, loc="upper left")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig6_safety_attribution.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 8 (NEW): v1.5 Ablations Hero (Budget CI + DelayedVFA Memory + Oracle 2x2 vs LP)
    # ------------------------------------------------------------------
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.09, 3.05), dpi=300)

    # Panel a: 200k - 48k profit delta with two-way crossed bootstrap 95% CIs on eval_ood_v15_final
    boot_map = {(b["scenario"], b["split"], b["metric"], b["a"], b["b"]): b for b in boot_list}
    short_scen = {
        "OLRShock-v0": "OLR",
        "FlexBiogas-v0": "Flex",
        "CoDigestionAmmonia-v0": "CoDig",
        "DelayedVFA-v0": "DelVFA",
    }
    y_labels, deltas, lo_err, hi_err, cols_a = [], [], [], [], []
    for scen in SCENARIO_ORDER:
        for algo in ("PPO", "PPO-Lag-FixCost", "SAC-Shield"):
            b = boot_map.get((scen, "eval_ood_v15_final", "net_profit_eur", f"{algo}@200k", f"{algo}@48k"))
            if b is None:
                continue
            y_labels.append(f"{short_scen[scen]} · {algo.replace('PPO-Lag-FixCost','FixCost')}")
            m = b["mean_diff"] / 1000.0
            deltas.append(m)
            lo_err.append(max(0.0, m - b["ci_low"] / 1000.0))
            hi_err.append(max(0.0, b["ci_high"] / 1000.0 - m))
            cols_a.append(cmap_ctrl.get(algo, "#1A202C"))
    yy = np.arange(len(y_labels))
    ax_a.axvline(0.0, color="#64748B", lw=0.8, ls="--")
    for yi, m, le, he, col in zip(yy, deltas, lo_err, hi_err, cols_a):
        ax_a.errorbar(m, yi, xerr=[[le], [he]], fmt="o", color=col, markersize=3.8, elinewidth=1.0, capsize=2.0)
    ax_a.set_yticks(yy)
    ax_a.set_yticklabels(y_labels, fontsize=6.1)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("200k − 48k profit (k€, 95% CI)", fontsize=7.0)
    ax_a.set_title("a  Budget effect (crossed CI)", loc="left", fontsize=7.8, fontweight="bold")
    ax_a.grid(True, axis="x", zorder=0)

    # Panel b: DelayedVFA memory ablation (profit vs violation on eval_ood_v15_final)
    mem_specs = [
        ("MPC", "det", "MPC", "#1D4E89", "D", (8, -2), "left"),
        ("PI", "det", "PI", "#738092", "s", (8, -3), "left"),
        ("PPO-Lag", "200k", "Lag-MLP", "#4DA6E0", "P", (-8, 6), "right"),
        ("PPO-Lag-FS11", "200k", "Lag-FS11", "#56B4E9", "^", (-8, -2), "right"),
        ("PPO-Lag-FS20", "200k", "Lag-FS20", "#1D4E89", "v", (-8, -8), "right"),
        ("RecurrentPPO", "200k", "RecPPO", "#7B4B94", "D", (-8, 2), "right"),
        ("SAC-Shield", "200k", "Sh-MLP", "#00806A", "o", (16, -9), "left"),
        ("SAC-Shield-FS11", "200k", "Sh-FS11", "#009E73", "^", (16, 6), "left"),
        ("SAC-Shield-FS20", "200k", "Sh-FS20", "#005A4B", "v", (16, -1), "left"),
    ]
    ax_b.axvspan(_stretch_x(0.0), _stretch_x(2.0), color="#E6F4F0", alpha=0.85, zorder=0)
    ax_b.axvline(_stretch_x(2.0), color="#00806A", lw=0.8, ls="--")
    for ctrl, btag, lbl, col, mk, offset_xy, ha_val in mem_specs:
        st = _group_stats(ep_df, "DelayedVFA-v0", "eval_ood_v15_final", ctrl, btag)
        if st is None:
            continue
        xv = _stretch_x(st["viol_exact_pct"])
        yv = st["profit_mean_keur"]
        ax_b.scatter(xv, yv, color=col, marker=mk, s=34, edgecolors="#FFFFFF", lw=0.5, zorder=3)
        arrow_kw = dict(arrowstyle="-", color=col, lw=0.5, alpha=0.7) if "Sh-" in lbl else None
        ax_b.annotate(
            lbl,
            (xv, yv),
            xytext=offset_xy,
            textcoords="offset points",
            fontsize=5.8,
            color=col,
            ha=ha_val,
            va="center",
            arrowprops=arrow_kw,
        )
    ax_b.set_xticks([_stretch_x(x) for x in (0, 2, 5, 20, 60)])
    ax_b.set_xticklabels(["0", "2", "5", "20", "60"], fontsize=6.6)
    ax_b.set_xlim(-0.3, _stretch_x(95.0))
    ax_b.set_ylim(28.0, 91.0)
    ax_b.set_xlabel("OOD-v1.5 violation (%)", fontsize=7.0)
    ax_b.set_ylabel("Profit (k€ / 60 d)", fontsize=7.0)
    ax_b.set_title("b  DelayedVFA memory (200k)", loc="left", fontsize=7.8, fontweight="bold")
    ax_b.grid(True, zorder=0)

    # Panel c: FlexBiogas P03 Oracle 2x2 vs PI, MPC, and exact LP ceiling on eval_ood_v15_final
    flex_specs = [
        ("PI", "PI", "#738092"),
        ("MPC", "MPC", "#1D4E89"),
        ("NMPC-Oracle-v1-H4-bc", "Or-v1 H4", "#94A3B8"),
        ("NMPC-Oracle-H4-bc", "Or H4 bc", "#475569"),
        ("NMPC-Oracle-H4-lbfgsb", "Or H4 LBF", "#64748B"),
        ("NMPC-Oracle-H12-bc", "Or H12 bc", "#1E293B"),
        ("NMPC-Oracle-H12-lbfgsb", "Or H12 LBF", "#0F172A"),
    ]
    fl_lbls, fl_vals, fl_cols = [], [], []
    for ctrl, lbl, col in flex_specs:
        st = _group_stats(ep_df, "FlexBiogas-v0", "eval_ood_v15_final", ctrl, "det")
        if st is not None:
            fl_lbls.append(lbl)
            fl_vals.append(st["profit_mean_keur"])
            fl_cols.append(col)
    if "eval_ood_v15_final" in lp_json:
        fl_lbls.append("Fixed LP")
        fl_vals.append(float(lp_json["eval_ood_v15_final"]["mean_replay_profit_keur"]))
        fl_cols.append("#00806A")
    yc = np.arange(len(fl_lbls))
    xmin_c = min(fl_vals) - 2.5
    xmax_c = max(fl_vals) + 4.8
    # Cleveland dot plot on focused profit range (avoids truncated-axis bar length distortion)
    for yi, v, col in zip(yc, fl_vals, fl_cols):
        ax_c.hlines(yi, xmin_c, v, color="#CBD5E1", lw=1.0, ls=":", zorder=2)
        ax_c.scatter([v], [yi], color=col, s=36, edgecolor="#FFFFFF", linewidth=0.5, zorder=4)
        ax_c.text(v + 0.55, yi, f"{v:.1f}", va="center", ha="left", fontsize=6.2, color="#1A202C", fontweight="bold" if col == "#00806A" else "normal")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(fl_lbls, fontsize=6.4)
    ax_c.invert_yaxis()
    ax_c.set_xlim(xmin_c, xmax_c)
    ax_c.set_xlabel("FlexBiogas OOD-v1.5 profit (k€)", fontsize=7.0)
    ax_c.set_title("c  P03 Oracle 2×2 vs LP", loc="left", fontsize=7.8, fontweight="bold")
    ax_c.grid(True, axis="x", zorder=0)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig8_v15_ablations.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res_dir = root / "results_v1_5"
    sub_dir = root / "submission_ems_v1_5"
    tab_dir = sub_dir / "tables"
    fig_dir = sub_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ep_df = pd.read_csv(res_dir / "benchmark_episodes_v1_5.csv")
    boot_list = json.loads((res_dir / "crossed_bootstrap_v1_5.json").read_text())

    curve_csvs = sorted(p for p in res_dir.glob("curves_*.csv") if "preflight" not in p.name)
    merged_curves_path = res_dir / "learning_curves_v1_5.csv"
    shards_complete = False
    if curve_csvs:
        # Check whether curve_csvs form a complete 0..N-1 shard set before overwriting merged archive
        shard_re = re.compile(r"shard(\d+)of(\d+)\.csv$")
        parsed = [m.groups() for p in curve_csvs if (m := shard_re.search(p.name))]
        if len(parsed) == len(curve_csvs):
            totals = {int(n) for _, n in parsed}
            indices = {int(i) for i, _ in parsed}
            if len(totals) == 1 and indices == set(range(next(iter(totals)))):
                shards_complete = True
    if shards_complete:
        curve_df = pd.concat([pd.read_csv(p) for p in curve_csvs], ignore_index=True)
        curve_df.to_csv(merged_curves_path, index=False)
    elif merged_curves_path.exists():
        curve_df = pd.read_csv(merged_curves_path)
    elif curve_csvs:
        raise RuntimeError(
            f"Incomplete curve shard set ({len(curve_csvs)} files) and no merged {merged_curves_path} found."
        )
    else:
        raise FileNotFoundError(
            f"Neither complete shard curve CSVs (curves_*.csv) nor merged archive ({merged_curves_path}) found in {res_dir}"
        )

    lp_canonical = res_dir / "flexbiogas_lp_ALL_shard0of8.json"
    if lp_canonical.exists():
        lp_json: dict[str, Any] = json.loads(lp_canonical.read_text())
    else:
        lp_files = sorted(res_dir.glob("flexbiogas_lp_*.json"))
        lp_json = json.loads(lp_files[0].read_text()) if lp_files else {}

    tokens = json.loads((sub_dir / "figure_scripts" / "design_tokens.json").read_text())

    id_stats = write_main_split_table(ep_df, "eval_id", tab_dir / "tab_main_id.tex", lp_json)
    ood_stats = write_main_split_table(ep_df, "eval_ood_v15_final", tab_dir / "tab_main_ood.tex", lp_json)
    write_budget_and_cost_table(ep_df, boot_list, "eval_ood_v15_final", tab_dir / "tab_budget_and_cost_ablation.tex")
    write_delayedvfa_memory_table(ep_df, boot_list, "eval_ood_v15_final", tab_dir / "tab_delayedvfa_memory.tex")
    write_oracle_mpc_ablation_table(ep_df, lp_json, "eval_ood_v15_final", tab_dir / "tab_oracle_mpc_ablation.tex")
    write_safety_ablation_table(ep_df, tab_dir / "tab_safety_ablation.tex")
    write_compute_table(ep_df, tab_dir / "tab_compute.tex")

    generate_figures(ep_df, curve_df, boot_list, lp_json, tokens, fig_dir)

    def _clean_json_val(v: Any) -> Any:
        if isinstance(v, Decimal):
            return str(v)
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            return None if not np.isfinite(fv) else fv
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v

    # Export strict RFC-8259 JSON machine-verified manuscript facts (no bare NaN tokens)
    facts: dict[str, Any] = {
        "total_episodes": int(len(ep_df)),
        "total_eval_steps": int(ep_df["steps"].sum()),
        "total_solver_failures": int(ep_df["solver_fails"].sum()),
        "min_pH": float(ep_df["min_pH"].min()),
        "max_vfa": float(ep_df["max_vfa"].max()),
        "lp_summary": {
            sp: {k: _clean_json_val(v) for k, v in val.items() if k != "episodes"}
            for sp, val in lp_json.items()
        },
        "eval_id": {
            sc: {
                c: {k: _clean_json_val(v) for k, v in st.items()}
                for c, st in sc_d.items()
            }
            for sc, sc_d in id_stats.items()
        },
        "eval_ood_v15_final": {
            sc: {
                c: {k: _clean_json_val(v) for k, v in st.items()}
                for c, st in sc_d.items()
            }
            for sc, sc_d in ood_stats.items()
        },
    }
    (res_dir / "manuscript_verified_facts.json").write_text(json.dumps(facts, indent=2, allow_nan=False))
    print("Built all v1.5 LaTeX tables, publication figures, and manuscript_verified_facts.json cleanly!")


if __name__ == "__main__":
    main()
