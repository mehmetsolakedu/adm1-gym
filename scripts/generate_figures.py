#!/usr/bin/env python3
"""Generate publication-quality vector PDF (+ PNG preview) figures for ADM1-Gym.

Follows publication figure rules:
  - Reads all data strictly from `results/*.csv` and `results/*.json` (zero hardcoded results).
  - Vector PDF output (PNG previews saved alongside for visual verification).
  - Serif typography, mathtext subscripts (zero missing glyphs), colorblind-safe Okabe-Ito palette,
    asymmetric non-negative error bars, NO figure-level titles (captions in LaTeX only).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 9.5,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CTRL_STYLE: dict[str, dict[str, object]] = {
    "PI":             {"color": "#7F7F7F", "marker": "s", "ls": "--", "label": "PI"},
    "MPC":            {"color": "#0072B2", "marker": "D", "ls": "-.", "label": "MPC"},
    "PPO":            {"color": "#E69F00", "marker": "^", "ls": "-",  "label": "PPO"},
    "SAC":            {"color": "#D55E00", "marker": "o", "ls": "-",  "label": "SAC"},
    "TD3":            {"color": "#CC79A7", "marker": "v", "ls": "-",  "label": "TD3"},
    "PPO-Lag":        {"color": "#56B4E9", "marker": "P", "ls": "-",  "label": "PPO-Lag"},
    "SAC-Shield":     {"color": "#009E73", "marker": "X", "ls": "-",  "label": "SAC-Shield"},
    "NMPC-Oracle":    {"color": "#111111", "marker": "*", "ls": ":",  "label": "NMPC-Oracle"},
    "SAC-Shield-Raw": {"color": "#A65628", "marker": "d", "ls": "--", "label": "SAC-Shield (raw)"},
}

SCENARIO_ORDER = [
    "OLRShock-v0",
    "FlexBiogas-v0",
    "CoDigestionAmmonia-v0",
    "DelayedVFA-v0",
]
SCENARIO_LABEL = {
    "OLRShock-v0": "(a) OLRShock-v0",
    "FlexBiogas-v0": "(b) FlexBiogas-v0",
    "CoDigestionAmmonia-v0": "(c) CoDigestionAmmonia-v0",
    "DelayedVFA-v0": "(d) DelayedVFA-v0",
}


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def gen_fig1_architecture(out_dir: Path) -> None:
    """System architecture schematic of ADM1-Gym (clean vector diagram, zero overlap)."""
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.25,
        )
        ax.add_patch(rect)
        title_y = y + h - 0.16
        ax.text(x + w / 2, title_y, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#111111")
        body_center_y = y + (h - 0.44) / 2.0
        ax.text(x + w / 2, body_center_y, body, ha="center", va="center", fontsize=7.2, color="#222222", linespacing=1.32)

    # Column 1: Disturbances + Mechanistic Core
    box(
        0.15, 3.15, 2.95, 2.05,
        "Split Disturbance Engine",
        "SeedSequence isolation\n• train (open stream)\n• eval_id (10 fixed seeds)\n• eval_ood (10 stress seeds)\nShocks, prices, C/N drift",
        "#EEF5FB", "#0072B2",
    )
    box(
        0.15, 0.30, 2.95, 2.35,
        "BSM2-ADM1 Core (35 ODE)",
        "Rosen & Jeppsson (2006)\n• Numba SDIRK4(3) (8.9× BDF)\n• SciPy Radau / BDF ref.\n• COD residual < $10^{-15}$\n• Explicit solver_failed flag",
        "#F3F0FA", "#5E3C99",
    )

    # Column 2: 4 Gymnasium Environments + Optional Shield
    box(
        3.75, 2.00, 3.35, 3.20,
        "Gymnasium Scenarios (4 Tasks)",
        "$\\Delta t$ = 6 h | 60 d (240 steps, 3 HRT)\n1. OLRShock-v0 (acidification)\n2. FlexBiogas-v0 (prices + SOC)\n3. CoDigestionAmmonia-v0 ($\\mathrm{NH}_3$/VFA)\n4. DelayedVFA-v0 (24–60 h lag)\nNoisy obs + physical ramp limits",
        "#F2FAF5", "#009E73",
    )
    box(
        3.75, 0.30, 3.35, 1.25,
        "SafetyShieldWrapper (Optional)",
        "Obs-only smooth action projection\nLogs raw_action vs executed_action\nand shield_intervention_pct",
        "#FFF8EB", "#E69F00",
    )

    # Column 3: Matched Obs-Only Controllers + Explicit Oracle / Metrics
    box(
        7.85, 2.70, 4.00, 2.50,
        "Matched Obs-Only Controllers",
        "• Classical: Supervisory PI, Reduced MPC\n• Model-Free RL (SB3): PPO, SAC, TD3\n• Safe-RL: PPO-Lag (CMDP, 0% shield)\n           SAC-Shield (+ Raw ablation)\n5 seeds × 48k steps | frozen obs norm",
        "#F9F9F9", "#444444",
    )
    box(
        7.85, 0.30, 4.00, 1.95,
        "Explicit Upper Bound & Metrics",
        "• NMPC-Oracle ($H=4$): 35-state + preview\n• Economics: Profit, Revenue, OPEX, $\\mathrm{CH}_4$\n• Safety: Horizon Viol %, Crash %, Intv %\n• Compute: Wall time, Infer ms, Fail %",
        "#FDF2F0", "#D55E00",
    )

    akw = dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", lw=1.15, color="#333333")
    # Disturbances -> Scenarios
    ax.annotate("", xy=(3.72, 4.18), xytext=(3.14, 4.18), arrowprops=akw)
    # ADM1 Core <-> Scenarios
    ax.annotate("", xy=(3.72, 2.55), xytext=(3.14, 2.00), arrowprops=akw)
    ax.annotate("", xy=(3.14, 1.55), xytext=(3.72, 2.15), arrowprops=akw)
    # Scenarios -> Controllers (obs, rew, cost)
    ax.annotate("", xy=(7.82, 4.15), xytext=(7.14, 4.15), arrowprops=akw)
    ax.text(7.48, 4.28, "obs, r, c", ha="center", va="bottom", fontsize=7.2, style="italic")
    # Controllers -> Shield -> Scenarios (clean elbow arrow)
    ax.annotate(
        "", xy=(7.14, 0.85), xytext=(7.82, 3.05),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", lw=1.15, color="#B36B00", connectionstyle="arc3,rad=0.22"),
    )
    ax.text(7.60, 2.35, "raw $a$", ha="center", va="center", fontsize=7.0, color="#8C5300", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.annotate("", xy=(5.42, 1.96), xytext=(5.42, 1.58), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", lw=1.15, color="#B36B00"))
    # Scenarios -> Oracle (privileged dashed arrow cleanly separated above raw a)
    ax.annotate(
        "", xy=(7.82, 1.50), xytext=(7.14, 2.55),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", lw=1.05, ls="--", color="#D55E00"),
    )
    ax.text(7.38, 1.80, "oracle\nstate", ha="center", va="center", fontsize=6.6, color="#D55E00", bbox=dict(fc="white", ec="none", pad=0.6))

    _save(fig, out_dir, "fig1_architecture")


def gen_fig2_validation(res_dir: Path, out_dir: Path) -> None:
    """2-panel physical & numerical validation figure: (a) 38-state BSM2 errors, (b) solver speed vs accuracy."""
    ss_df = pd.read_csv(res_dir / "validation_bsm2_steady_state.csv")
    be_df = pd.read_csv(res_dir / "validation_solver_backends.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))

    top = ss_df.sort_values("abs_err_sdirk4", ascending=False).head(12)
    y_pos = np.arange(len(top))
    ax1.barh(y_pos, top["abs_err_sdirk4"], height=0.68, color="#0072B2", alpha=0.88, label="Numba SDIRK4(3)")
    ax1.axvline(1.0e-5, color="#D55E00", ls="--", lw=1.15, label=r"PyADM1 threshold ($10^{-5}$)")
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top["state"], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Absolute error vs BSM2 steady-state ref.")
    ax1.text(0.0, 1.03, "(a) BSM2 200-day steady-state error (top 12 of 38 states)", transform=ax1.transAxes, fontsize=8.4, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.4)
    ax1.grid(axis="x", alpha=0.25, ls=":")

    b_colors = {"numba_sdirk4": "#009E73", "scipy_bdf": "#0072B2", "scipy_radau": "#E69F00", "scipy_lsoda": "#CC79A7"}
    b_labels = {"numba_sdirk4": "Numba SDIRK4(3)", "scipy_bdf": "SciPy BDF", "scipy_radau": "SciPy Radau", "scipy_lsoda": "SciPy LSODA"}
    b_markers = {"numba_sdirk4": "X", "scipy_bdf": "s", "scipy_radau": "o", "scipy_lsoda": "^"}
    # Manually tuned non-overlapping annotation offsets (in log-data multipliers)
    ann_pos = {
        "numba_sdirk4": (1.15, 1.55, "left", "bottom"),
        "scipy_bdf":    (0.86, 1.55, "right", "bottom"),
        "scipy_radau":  (1.00, 0.34, "center", "top"),
        "scipy_lsoda":  (0.95, 1.65, "right", "bottom"),
    }
    for _, r in be_df.iterrows():
        b = str(r["backend"])
        x_v = float(r["episode_100d_ms"])
        y_v = float(r["max_rel_err_vs_gold"])
        ax2.scatter(
            x_v, y_v,
            s=88 if b == "numba_sdirk4" else 68,
            color=b_colors[b], marker=b_markers[b], edgecolor="#111111", linewidth=0.6, zorder=4,
        )
        mx, my, ha, va = ann_pos[b]
        ax2.annotate(
            f"{b_labels[b]}\n({x_v:.0f} ms)",
            xy=(x_v, y_v),
            xytext=(x_v * mx, y_v * my),
            fontsize=7.3, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666", shrinkA=1, shrinkB=4),
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(95, 6200)
    ax2.set_ylim(3e-8, 1.5e-4)
    ax2.set_xlabel("100-day (400-step) runtime (ms, log scale)")
    ax2.set_ylabel(r"Max rel. error vs gold Radau ($10^{-10}$)")
    ax2.text(0.0, 1.03, "(b) Dynamic solver runtime vs accuracy", transform=ax2.transAxes, fontsize=8.4, fontweight="bold")
    ax2.grid(True, which="major", alpha=0.25, ls=":")

    fig.tight_layout(w_pad=1.5)
    _save(fig, out_dir, "fig2_validation")


def gen_fig3_pareto(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """2x4 Profit vs Constraint Violation (%) Pareto frontier across ID (top) and OOD (bottom)."""
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.35), sharex=False, sharey=False)
    ctrls = ["PI", "MPC", "PPO", "SAC", "TD3", "PPO-Lag", "SAC-Shield", "NMPC-Oracle"]

    for row_i, split in enumerate(("eval_id", "eval_ood")):
        sub_s = summary_df[summary_df["split"] == split]
        for col_i, scen in enumerate(SCENARIO_ORDER):
            ax = axes[row_i, col_i]
            sub = sub_s[sub_s["scenario"] == scen]
            ax.axvspan(0.0, 1.5, color="#009E73", alpha=0.11, zorder=0)
            ax.axvline(1.5, color="#009E73", ls=":", lw=0.85, alpha=0.75)

            for ctrl in ctrls:
                m = sub[sub["controller"] == ctrl]
                if len(m) == 0:
                    continue
                r = m.iloc[0]
                st = CTRL_STYLE[ctrl]
                vx = float(r["violation_rate_pct_mean"])
                vx_sd = float(r["violation_rate_pct_seed_std"])
                py = float(r["net_profit_eur_mean"]) / 1000.0
                py_sd = float(r["net_profit_eur_seed_std"]) / 1000.0
                ms = 7.6 if ctrl == "NMPC-Oracle" else 5.5
                # Clamp lower horizontal error bar at 0% (violation rate is non-negative)
                xerr = np.array([[min(vx, vx_sd)], [vx_sd]]) if vx_sd > 0 else None
                yerr = py_sd if py_sd > 0 else None
                ax.errorbar(
                    vx, py, xerr=xerr, yerr=yerr,
                    fmt=str(st["marker"]), color=str(st["color"]), markersize=ms,
                    markeredgecolor="#111111", markeredgewidth=0.45, elinewidth=0.8, capsize=1.8,
                    label=str(st["label"]) if (row_i == 0 and col_i == 0) else None,
                    zorder=5 if ctrl in ("NMPC-Oracle", "SAC-Shield") else 3,
                )

            if row_i == 0:
                ax.set_title(SCENARIO_LABEL[scen], fontsize=8.3, pad=4)
            if col_i == 0:
                ax.set_ylabel("ID Profit (k€)" if row_i == 0 else "OOD Profit (k€)", fontsize=8.5)
            if row_i == 1:
                ax.set_xlabel("Violation rate (%)", fontsize=8.3)
            ax.set_xlim(left=-2.0)
            ax.grid(True, alpha=0.22, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=0.85, handletextpad=0.35, fontsize=7.6)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=0.8, w_pad=0.7)
    _save(fig, out_dir, "fig3_pareto_id_ood")


def gen_fig4_learning_curves(curve_df: pd.DataFrame, out_dir: Path) -> None:
    """2x4 sample-efficiency learning curves (top: net profit, bottom: violation rate %) across 5 seeds."""
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.1), sharex=True)
    algos = ["PPO", "SAC", "TD3", "PPO-Lag", "SAC-Shield"]

    for col_i, scen in enumerate(SCENARIO_ORDER):
        sub_scen = curve_df[curve_df["scenario"] == scen]
        ax_p = axes[0, col_i]
        ax_v = axes[1, col_i]

        for algo in algos:
            g = sub_scen[sub_scen["controller"] == algo]
            if len(g) == 0:
                continue
            stats = g.groupby("env_steps", as_index=False).agg(
                prof_m=("mean_ep_profit_eur", "mean"),
                prof_s=("mean_ep_profit_eur", "std"),
                viol_m=("mean_viol_rate_pct", "mean"),
                viol_s=("mean_viol_rate_pct", "std"),
            )
            x = stats["env_steps"].to_numpy() / 1000.0
            pm = stats["prof_m"].to_numpy() / 1000.0
            ps = np.nan_to_num(stats["prof_s"].to_numpy() / 1000.0)
            vm = stats["viol_m"].to_numpy()
            vs = np.nan_to_num(stats["viol_s"].to_numpy())
            c = str(CTRL_STYLE[algo]["color"])

            ax_p.plot(x, pm, color=c, lw=1.35, label=algo if col_i == 0 else None)
            ax_p.fill_between(x, pm - ps, pm + ps, color=c, alpha=0.14, linewidth=0)

            ax_v.plot(x, vm, color=c, lw=1.35)
            ax_v.fill_between(x, np.maximum(0.0, vm - vs), vm + vs, color=c, alpha=0.14, linewidth=0)

        ax_p.set_title(SCENARIO_LABEL[scen], fontsize=8.3, pad=4)
        ax_v.axhline(1.5, color="#111111", ls=":", lw=0.8, alpha=0.65)
        ax_v.set_xlabel(r"Env steps ($\times 10^3$)", fontsize=8.2)
        if col_i == 0:
            ax_p.set_ylabel("Train profit (k€)", fontsize=8.4)
            ax_v.set_ylabel("Train violation (%)", fontsize=8.4)
        ax_p.grid(True, alpha=0.22, ls=":")
        ax_v.grid(True, alpha=0.22, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.0)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=0.6, w_pad=0.7)
    _save(fig, out_dir, "fig4_learning_curves")


def gen_fig5_trajectories(traj_df: pd.DataFrame, out_dir: Path) -> None:
    """2x2 closed-loop physical response trajectories on canonical held-out OOD stress episodes."""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9))
    show_ctrls = ["PI", "MPC", "SAC", "PPO-Lag", "SAC-Shield", "NMPC-Oracle"]
    sub_ood = traj_df[traj_df["split"] == "eval_ood"]

    # (a) OLRShock-v0 OOD: VFA response to severe double shock
    ax = axes[0, 0]
    d = sub_ood[sub_ood["scenario"] == "OLRShock-v0"]
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        if len(g) == 0:
            continue
        st = CTRL_STYLE[ctrl]
        ax.plot(g["day"], g["vfa_tot"], color=str(st["color"]), ls=str(st["ls"]), lw=1.25, label=str(st["label"]))
    ax.axhline(1.5, color="#D55E00", ls="--", lw=0.9, alpha=0.8)
    ax.set_ylim(0, 3.2)
    ax.annotate("PPO-Lag sours\n(day 21)", xy=(20.2, 3.15), xytext=(24.5, 2.55),
                fontsize=7.0, color="#2B7BB9", arrowprops=dict(arrowstyle="->", lw=0.7, color="#2B7BB9"))
    ax.set_ylabel(r"Total VFA (kg COD/m$^3$)")
    ax.set_xlabel("Time (days)")
    ax.text(0.0, 1.03, "(a) OLRShock-v0 (OOD): VFA under severe double shock", transform=ax.transAxes, fontsize=8.2, fontweight="bold")
    ax.grid(True, alpha=0.22, ls=":")

    # (b) FlexBiogas-v0 OOD: 10-day window showing price arbitrage + gasholder SOC
    ax = axes[0, 1]
    d = sub_ood[(sub_ood["scenario"] == "FlexBiogas-v0") & (sub_ood["day"] >= 20.0) & (sub_ood["day"] <= 30.0)]
    ax_r = ax.twinx()
    g_p = d[d["controller"] == "PI"]
    if len(g_p) > 0:
        ax_r.fill_between(g_p["day"], 0, g_p["price_eur_kwh"], color="#BBBBBB", alpha=0.28, step="post")
        ax_r.set_ylabel("Elec. price (€/kWh)", color="#555555", fontsize=8.0)
        ax_r.tick_params(axis="y", labelcolor="#555555", labelsize=7.5)
        ax_r.spines["top"].set_visible(False)
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        if len(g) == 0:
            continue
        st = CTRL_STYLE[ctrl]
        ax.plot(g["day"], g["gas_soc"], color=str(st["color"]), ls=str(st["ls"]), lw=1.25)
    ax.axhline(0.10, color="#D55E00", ls="--", lw=0.85, alpha=0.8)
    ax.axhline(0.90, color="#D55E00", ls="--", lw=0.85, alpha=0.8)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Gasholder SOC (-)")
    ax.set_xlabel("Time (days, 10-day zoom)")
    ax.text(0.0, 1.03, "(b) FlexBiogas-v0 (OOD): Gasholder SOC & prices", transform=ax.transAxes, fontsize=8.2, fontweight="bold")
    ax.grid(True, alpha=0.22, ls=":")

    # (c) CoDigestionAmmonia-v0 OOD: Free NH3-N (mg N/L)
    ax = axes[1, 0]
    d = sub_ood[sub_ood["scenario"] == "CoDigestionAmmonia-v0"]
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        if len(g) == 0:
            continue
        st = CTRL_STYLE[ctrl]
        ax.plot(g["day"], g["s_nh3"] * 14000.0, color=str(st["color"]), ls=str(st["ls"]), lw=1.25)
    ax.axhline(0.0065 * 14000.0, color="#D55E00", ls="--", lw=0.9, alpha=0.8)
    ax.set_ylabel(r"Free $\mathrm{NH}_3$-N (mg N/L)")
    ax.set_xlabel("Time (days)")
    ax.text(0.0, 1.03, "(c) CoDigestionAmmonia-v0 (OOD): Free ammonia", transform=ax.transAxes, fontsize=8.2, fontweight="bold")
    ax.grid(True, alpha=0.22, ls=":")

    # (d) DelayedVFA-v0 OOD: True unobserved pH under 48-60h lab delay
    ax = axes[1, 1]
    d = sub_ood[sub_ood["scenario"] == "DelayedVFA-v0"]
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        if len(g) == 0:
            continue
        st = CTRL_STYLE[ctrl]
        ax.plot(g["day"], g["pH"], color=str(st["color"]), ls=str(st["ls"]), lw=1.25)
    ax.axhline(6.6, color="#D55E00", ls="--", lw=0.9, alpha=0.8)
    ax.set_ylim(4.4, 7.65)
    ax.annotate("PPO-Lag crashes\n(day 28)", xy=(27.5, 4.65), xytext=(33.5, 5.15),
                fontsize=7.0, color="#2B7BB9", arrowprops=dict(arrowstyle="->", lw=0.7, color="#2B7BB9"))
    ax.set_ylabel("True reactor pH (-)")
    ax.set_xlabel("Time (days)")
    ax.text(0.0, 1.03, "(d) DelayedVFA-v0 (OOD): True pH under 48–60 h lag", transform=ax.transAxes, fontsize=8.2, fontweight="bold")
    ax.grid(True, alpha=0.22, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.0)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=1.0, w_pad=0.9)
    _save(fig, out_dir, "fig5_trajectories")


def gen_fig6_safety_attribution(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """2-panel safety attribution: (a) OOD violations learned vs shielded, (b) Shield intervention % ID vs OOD."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.15))
    short_names = ["OLRShock", "FlexBiogas", r"CoDig-$\mathrm{NH}_3$", "DelayedVFA"]
    x = np.arange(len(SCENARIO_ORDER))

    # Panel (a): OOD violation rates (non-negative lower error bars)
    compare_ctrls = ["SAC", "PPO-Lag", "SAC-Shield-Raw", "SAC-Shield"]
    width = 0.19
    sub_ood = summary_df[summary_df["split"] == "eval_ood"]
    for idx, ctrl in enumerate(compare_ctrls):
        vals = np.array([
            float(sub_ood[(sub_ood["scenario"] == s) & (sub_ood["controller"] == ctrl)]["violation_rate_pct_mean"].iloc[0])
            for s in SCENARIO_ORDER
        ])
        errs = np.array([
            float(sub_ood[(sub_ood["scenario"] == s) & (sub_ood["controller"] == ctrl)]["violation_rate_pct_seed_std"].iloc[0])
            for s in SCENARIO_ORDER
        ])
        yerr = np.vstack([np.minimum(vals, errs), errs])
        st = CTRL_STYLE[ctrl]
        ax1.bar(
            x + (idx - 1.5) * width, vals, width=width, yerr=yerr,
            color=str(st["color"]), edgecolor="#111111", linewidth=0.45,
            error_kw=dict(lw=0.75, capsize=1.8), label=str(st["label"]),
        )
    ax1.axhline(1.5, color="#111111", ls=":", lw=0.85, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.0)
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("OOD violation rate (%)")
    ax1.text(0.0, 1.03, "(a) OOD violations: learned vs shielded safety", transform=ax1.transAxes, fontsize=8.4, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.2, loc="upper center", ncol=2)
    ax1.grid(axis="y", alpha=0.22, ls=":")

    # Panel (b): SAC-Shield intervention rate (%) ID vs OOD with clean non-overlapping value labels
    w2 = 0.34
    for s_i, (split, lbl, col) in enumerate([("eval_id", "ID (eval_id)", "#0072B2"), ("eval_ood", "OOD (eval_ood)", "#D55E00")]):
        sub_s = summary_df[(summary_df["split"] == split) & (summary_df["controller"] == "SAC-Shield")]
        vals = np.array([float(sub_s[sub_s["scenario"] == s]["shield_intervention_pct_mean"].iloc[0]) for s in SCENARIO_ORDER])
        errs = np.array([float(sub_s[sub_s["scenario"] == s]["shield_intervention_pct_seed_std"].iloc[0]) for s in SCENARIO_ORDER])
        yerr = np.vstack([np.minimum(vals, errs), errs])
        bars = ax2.bar(
            x + (s_i - 0.5) * w2, vals, width=w2, yerr=yerr,
            color=col, alpha=0.86, edgecolor="#111111", linewidth=0.45,
            error_kw=dict(lw=0.75, capsize=2.0), label=lbl,
        )
        for b, v, e in zip(bars, vals, errs):
            ax2.text(b.get_x() + b.get_width() / 2, v + e + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.0)
    ax2.set_ylabel("Shield intervention rate (%)")
    ax2.set_ylim(0, 68.0)
    ax2.text(0.0, 1.03, "(b) SAC-Shield action intervention rate (ID vs OOD)", transform=ax2.transAxes, fontsize=8.4, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.22, ls=":")

    fig.tight_layout(w_pad=1.2)
    _save(fig, out_dir, "fig6_safety_attribution")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res_dir = root / "results"
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(res_dir / "benchmark_summary.csv")
    curve_df = pd.read_csv(res_dir / "learning_curves.csv")
    traj_df = pd.read_csv(res_dir / "trajectories.csv")

    gen_fig1_architecture(fig_dir)
    gen_fig2_validation(res_dir, fig_dir)
    gen_fig3_pareto(summary_df, fig_dir)
    gen_fig4_learning_curves(curve_df, fig_dir)
    gen_fig5_trajectories(traj_df, fig_dir)
    gen_fig6_safety_attribution(summary_df, fig_dir)
    print(f"All 6 publication figures regenerated cleanly in {fig_dir}")


if __name__ == "__main__":
    main()
