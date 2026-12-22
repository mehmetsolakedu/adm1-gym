#!/usr/bin/env python3
"""Printed Figure 5: Illustrative closed-loop archival eval_ood trajectories (seed 0, eval_seed 20000).

Reads archived physical trajectories from results/trajectories.csv and plots forcing strips,
admissible intervals for each displayed variable (distinct from combined safety),
shield-active ticks, and right-edge min--median--max range summaries.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_common import (
    MM_TO_IN,
    REPO_ROOT,
    RESULTS_DIR,
    add_panel_label,
    apply_editorial_style,
    load_tokens,
    save_dual,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from adm1_gym.envs.disturbances import EVAL_OOD_SEEDS, generate_disturbances


def _draw_marginal_strip(
    ax_m: plt.Axes,
    df_scen: pd.DataFrame,
    col_name: str,
    ctrls: list[str],
    ctrls_tok: dict,
    sem: dict,
    y_lim: tuple[float, float],
    scale: float = 1.0,
    safe_band: tuple[float, float] | None = None,
    limit_lines: list[float] | None = None,
) -> None:
    """Draw compact aligned right-edge min-max + median range strip per controller."""
    ax_m.set_ylim(*y_lim)
    ax_m.set_xlim(-0.7, len(ctrls) - 0.3)
    if safe_band is not None:
        ax_m.axhspan(safe_band[0], safe_band[1], facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.65, zorder=0)
    if limit_lines:
        for lv in limit_lines:
            ax_m.axhline(lv, color=sem["warning_loss"], ls="--", lw=0.85, alpha=0.8, zorder=1)

    for idx, ctrl in enumerate(ctrls):
        g = df_scen[df_scen["controller"] == ctrl]
        if len(g) == 0:
            continue
        vals = g[col_name].to_numpy(dtype=float) * scale
        vmin, vmed, vmax = float(np.nanmin(vals)), float(np.nanmedian(vals)), float(np.nanmax(vals))
        c = ctrls_tok[ctrl]["color"]

        lo_clip = max(vmin, y_lim[0])
        hi_clip = min(vmax, y_lim[1])
        ax_m.plot([idx, idx], [lo_clip, hi_clip], color=c, lw=1.6, alpha=0.85, solid_capstyle="round", zorder=3)
        ax_m.scatter(
            [idx],
            [np.clip(vmed, y_lim[0], y_lim[1])],
            s=18,
            marker=ctrls_tok[ctrl]["marker"],
            color=c,
            edgecolor="#FFFFFF",
            lw=0.45,
            zorder=4,
        )
        if vmax > y_lim[1]:
            ax_m.scatter([idx], [y_lim[1] - 0.03 * (y_lim[1] - y_lim[0])], marker="^", s=16, color=c, zorder=5)
        if vmin < y_lim[0]:
            ax_m.scatter([idx], [y_lim[0] + 0.03 * (y_lim[1] - y_lim[0])], marker="v", s=16, color=c, zorder=5)

    ax_m.spines["left"].set_color(sem["border_subtle"])
    ax_m.spines["left"].set_linewidth(0.55)
    ax_m.spines["bottom"].set_visible(False)
    ax_m.set_xticks([])
    ax_m.tick_params(axis="y", left=False, labelleft=False)
    ax_m.set_xlabel("Range", fontsize=6.9, color=sem["ink_secondary"], labelpad=4)


def _style_top_strip(ax_t: plt.Axes, sem: dict) -> None:
    ax_t.spines["bottom"].set_color(sem["border_subtle"])
    ax_t.spines["bottom"].set_linewidth(0.55)
    ax_t.spines["left"].set_linewidth(0.55)
    ax_t.spines["left"].set_color(sem["ink_secondary"])
    ax_t.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_t.tick_params(axis="y", labelsize=6.9, length=2.0, pad=2)


def _plot_traj_curve(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    ctrl: str,
    ct: dict,
    step_every: int,
    z: int,
) -> None:
    """Plot trajectory with sparse white-edged markers on the 3 solid RL curves for grayscale/CVD."""
    solid_rl = {"SAC": 0, "PPO-Lag": 1, "SAC-Shield": 2}
    lw = float(ct["linewidth"])
    if ctrl in solid_rl:
        phase = int(solid_rl[ctrl] * max(1, step_every // 3))
        ax.plot(
            x,
            y,
            color=ct["color"],
            ls=ct["linestyle"],
            lw=lw,
            marker=ct["marker"],
            markevery=(phase, step_every),
            markersize=3.7 if ctrl == "SAC-Shield" else 3.5,
            markerfacecolor=ct["color"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.45,
            zorder=z,
        )
    else:
        ax.plot(x, y, color=ct["color"], ls=ct["linestyle"], lw=lw, zorder=z)


def build_fig5() -> None:
    tokens = load_tokens()
    apply_editorial_style(tokens)

    sem = tokens["palette"]["semantic"]
    ctrls_tok = tokens["palette"]["controllers"]
    sz = tokens["typography"]["sizes_pt"]
    st = tokens["strokes_and_layout"]

    traj_df = pd.read_csv(RESULTS_DIR / "trajectories.csv")
    sub_ood = traj_df[traj_df["split"] == "eval_ood"]
    show_ctrls = ["PI", "MPC", "SAC", "PPO-Lag", "SAC-Shield", "NMPC-Oracle"]

    t_edges = np.arange(241, dtype=float) * 0.25
    d_olr = generate_disturbances("OLRShock-v0", 240, 0.25, "eval_ood", EVAL_OOD_SEEDS[0])
    d_cod = generate_disturbances("CoDigestionAmmonia-v0", 240, 0.25, "eval_ood", EVAL_OOD_SEEDS[0])
    d_del = generate_disturbances("DelayedVFA-v0", 240, 0.25, "eval_ood", EVAL_OOD_SEEDS[0])

    w_in = 180.0 * MM_TO_IN
    h_in = 140.0 * MM_TO_IN
    fig = plt.figure(figsize=(w_in, h_in))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.28)

    def make_quadrant(cell):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=cell, height_ratios=[0.34, 1.0], width_ratios=[1.0, 0.14], hspace=0.10, wspace=0.075
        )
        ax_t = fig.add_subplot(inner[0, 0])
        ax_main = fig.add_subplot(inner[1, 0], sharex=ax_t)
        ax_m = fig.add_subplot(inner[1, 1])
        return ax_t, ax_main, ax_m

    # =========================================================================
    # Quadrant a: OLRShock-v0 (OOD) — Triple shock COD forcing + VFA response
    # =========================================================================
    ax_t, ax, ax_m = make_quadrant(outer[0, 0])
    d = sub_ood[sub_ood["scenario"] == "OLRShock-v0"]

    cod_in = d_olr.influent_seq[:240, 0] + d_olr.influent_seq[:240, 6] + d_olr.influent_seq[:240, 13] + d_olr.influent_seq[:240, 15]
    ax_t.fill_between(
        t_edges, 0, np.append(cod_in, cod_in[-1]), step="post",
        color=sem["baseline_1_tint"], edgecolor=sem["baseline_1"], lw=0.75, zorder=2,
    )
    ss_olr = d[d["controller"] == "SAC-Shield"]
    intv_days = ss_olr[ss_olr["shield_intervened"] == 1]["day"].to_numpy() - 0.25
    if len(intv_days):
        ax_t.vlines(intv_days, 185, 218, color=sem["primary_proposed"], lw=0.75, alpha=0.85, zorder=3)
    ax_t.set_ylim(0, 232)
    ax_t.set_yticks([0, 150])
    ax_t.set_ylabel("COD$_{\\mathrm{shock}}$\n(kg/m$^3$)", fontsize=6.8, color=sem["ink_secondary"], labelpad=2, linespacing=1.32)
    ax_t.text(59.2, 118, "Shock 3", fontsize=6.8, color=sem["baseline_1"], ha="right", va="center", fontweight="bold")
    ax_t.text(32.8, 118, "Shocks\n1–2", fontsize=6.8, color=sem["baseline_1"], ha="center", va="center", fontweight="bold", linespacing=1.05)
    ax_t.annotate("", xy=(25.8, 118), xytext=(28.6, 118), arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20", lw=0.65, color=sem["baseline_1"]))
    _style_top_strip(ax_t, sem)
    add_panel_label(ax_t, "a", "OLRShock-v0 (OOD): VFA under triple shock", tokens, x_letter=-0.16, y_pos=1.12, x_title=-0.02)

    y_lim_a = (0.0, 5.15)
    ax.axhspan(0.0, 1.5, facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.65, zorder=0)
    ax.axhline(1.5, color=sem["warning_loss"], ls="--", lw=0.95, alpha=0.85, zorder=1)
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        ct = ctrls_tok[ctrl]
        z = 5 if ctrl in ("SAC-Shield", "NMPC-Oracle") else (4 if ctrl == "PPO-Lag" else 3)
        _plot_traj_curve(ax, g["day"].to_numpy(), g["vfa_tot"].to_numpy(), ctrl, ct, step_every=28, z=z)

    ppolag_olr = d[d["controller"] == "PPO-Lag"]
    term_olr_day = float(ppolag_olr["day"].iloc[-1])
    term_olr_vfa = float(ppolag_olr["vfa_tot"].iloc[-1])
    ax.annotate(
        f"PPO-Lag sours\n(day {term_olr_day:.1f}, {term_olr_vfa:.1f} kg/m³)",
        xy=(term_olr_day, y_lim_a[1] - 0.05),
        xytext=(25.5, 3.85),
        fontsize=float(sz["micro_annotation_min"]),
        color=ctrls_tok["PPO-Lag"]["color"],
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.12,
        arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.24", lw=0.75, color=ctrls_tok["PPO-Lag"]["color"]),
    )
    # Shifted cleanly left/above SAC peak at day 11 with unit, completely clear of curve crest!
    ax.annotate(
        "SAC peak:\n4.21 kg/m³",
        xy=(10.9, 4.24),
        xytext=(1.0, 4.70),
        fontsize=float(sz["micro_annotation_min"]),
        color=ctrls_tok["SAC"]["color"],
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.08,
        arrowprops=dict(arrowstyle="-", lw=0.6, color=ctrls_tok["SAC"]["color"]),
    )
    ax.text(59.0, 1.62, "VFA limit (1.5)", fontsize=6.8, color=sem["warning_loss"], ha="right", va="bottom")
    ax.set_xlim(0, 60)
    ax.set_ylim(*y_lim_a)
    ax.set_ylabel(r"Total VFA (kg COD/m$^3$)", fontsize=float(sz["axis_label"]))
    ax.set_xlabel("Time (days)", fontsize=float(sz["axis_label"]))
    ax.grid(True, which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.75)

    _draw_marginal_strip(ax_m, d, "vfa_tot", show_ctrls, ctrls_tok, sem, y_lim_a, safe_band=(0.0, 1.5), limit_lines=[1.5])

    # =========================================================================
    # Quadrant b: FlexBiogas-v0 (OOD, days 20-30 zoom) — Price strip + SOC
    # =========================================================================
    ax_t, ax, ax_m = make_quadrant(outer[0, 1])
    d = sub_ood[(sub_ood["scenario"] == "FlexBiogas-v0") & (sub_ood["day"] >= 20.0) & (sub_ood["day"] <= 30.0)]

    g_p = d[(d["controller"] == "PI") & (d["day"] > 20.0) & (d["day"] <= 30.0)].sort_values("day")
    bar_centers = g_p["day"].to_numpy() - 0.125
    prices = g_p["price_eur_kwh"].to_numpy()
    bar_colors = [
        sem["warning_loss"] if p < 0.0 else (sem["accent_amber"] if p >= 0.28 else "#94A3B8")
        for p in prices
    ]
    # Soft negative-price floor tint below 0.0 so -0.02 EUR/kWh bars stand out unmistakably
    ax_t.axhspan(-0.10, 0.0, facecolor=sem["warning_loss_tint"], edgecolor="none", lw=0, alpha=0.90, zorder=0)
    ax_t.axhline(0.0, color=sem["ink_primary"], lw=0.65, zorder=1)
    ax_t.bar(bar_centers, prices, width=0.23, color=bar_colors, edgecolor="none", alpha=0.92, zorder=2)
    ax_t.set_ylim(-0.10, 0.52)
    ax_t.set_yticks([0.0, 0.3])
    ax_t.set_ylabel("€/kWh", fontsize=6.9, color=sem["ink_secondary"], labelpad=2)
    min_p_idx = int(np.argmin(prices))
    ax_t.annotate(
        "Neg. price (−0.02)",
        xy=(float(bar_centers[min_p_idx]), float(prices[min_p_idx])),
        xytext=(23.8, 0.36),
        fontsize=6.8,
        color=sem["warning_loss"],
        ha="center",
        va="bottom",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20", lw=0.65, color=sem["warning_loss"]),
    )
    ax_t.text(28.0, 0.44, "Peak spike (≤0.42)", fontsize=6.5, color="#A87400", ha="center", va="center", fontweight="bold")
    _style_top_strip(ax_t, sem)
    add_panel_label(ax_t, "b", "FlexBiogas-v0 (OOD): Price dispatch & SOC", tokens, x_letter=-0.16, y_pos=1.12, x_title=-0.02)

    y_lim_b = (0.0, 1.04)
    ax.axhspan(0.10, 0.90, facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.65, zorder=0)
    ax.axhline(0.10, color=sem["warning_loss"], ls="--", lw=0.90, alpha=0.85, zorder=1)
    ax.axhline(0.90, color=sem["warning_loss"], ls="--", lw=0.90, alpha=0.85, zorder=1)
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        ct = ctrls_tok[ctrl]
        z = 5 if ctrl in ("SAC-Shield", "NMPC-Oracle") else 3
        _plot_traj_curve(ax, g["day"].to_numpy(), g["gas_soc"].to_numpy(), ctrl, ct, step_every=6, z=z)

    ax.text(20.2, 0.925, "Upper SOC (0.90)", fontsize=6.8, color=sem["warning_loss"], ha="left", va="bottom")
    ax.text(20.2, 0.018, "Lower SOC (0.10)", fontsize=6.8, color=sem["warning_loss"], ha="left", va="bottom")
    ax.set_xlim(20.0, 30.0)
    ax.set_ylim(*y_lim_b)
    ax.set_ylabel("Gasholder SOC (-)", fontsize=float(sz["axis_label"]))
    ax.set_xlabel("Time (days, 10-day zoom)", fontsize=float(sz["axis_label"]))
    ax.grid(True, which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.75)

    _draw_marginal_strip(ax_m, d, "gas_soc", show_ctrls, ctrls_tok, sem, y_lim_b, safe_band=(0.10, 0.90), limit_lines=[0.10, 0.90])

    # =========================================================================
    # Quadrant c: CoDigestionAmmonia-v0 (OOD) — N-surge/C-slug + Free NH3-N
    # =========================================================================
    ax_t, ax, ax_m = make_quadrant(outer[1, 0])
    d = sub_ood[sub_ood["scenario"] == "CoDigestionAmmonia-v0"]

    tan_a = d_cod.stream_a_seq[:240, 10] * 1000.0
    su_b = d_cod.stream_b_seq[:240, 0]
    da_jumps = np.where(np.abs(np.diff(np.log(tan_a))) > 0.25)[0] + 1
    db_jumps = np.where(np.abs(np.diff(np.log(su_b))) > 0.25)[0] + 1
    a_start_d, a_end_d = float(da_jumps[0]) * 0.25, float(da_jumps[-1]) * 0.25
    b_start_d, b_end_d = float(db_jumps[0]) * 0.25, float(db_jumps[-1]) * 0.25
    ax_t.axvspan(a_start_d, a_end_d, facecolor=sem["baseline_2_tint"], edgecolor="none", lw=0, alpha=0.95, zorder=1)
    ax_t.axvspan(b_start_d, b_end_d, facecolor=sem["baseline_1_tint"], edgecolor="none", lw=0, alpha=0.95, zorder=1)
    tan_rel = tan_a / tan_a[0]
    su_rel = su_b / su_b[0]
    ax_t.step(t_edges, np.append(tan_rel, tan_rel[-1]), where="post", color=sem["baseline_2"], lw=1.0, zorder=2)
    ax_t.step(t_edges, np.append(su_rel, su_rel[-1]), where="post", color=sem["baseline_1"], lw=0.9, ls="--", zorder=2)
    ss_cod = d[d["controller"] == "SAC-Shield"]
    intv_cod = ss_cod[ss_cod["shield_intervened"] == 1]["day"].to_numpy() - 0.25
    if len(intv_cod):
        ax_t.vlines(intv_cod, 2.92, 3.28, color=sem["primary_proposed"], lw=0.75, alpha=0.85, zorder=3)
    ax_t.set_ylim(0.50, 3.40)
    ax_t.set_yticks([1.0, 2.0])
    ax_t.set_ylabel("Rel. conc.", fontsize=6.9, color=sem["ink_secondary"], labelpad=2)
    # Strictly ABOVE curve peaks (~1.95) and strictly BELOW shield ticks (2.92)!
    ax_t.text(0.5 * (a_start_d + a_end_d), 2.48, r"+65% $S_{\mathrm{IN}}$", fontsize=6.6, color=sem["baseline_2"], ha="center", va="center", fontweight="bold")
    ax_t.text(0.5 * (b_start_d + b_end_d), 2.48, r"+55% $S_{\mathrm{su}}$", fontsize=6.6, color=sem["baseline_1"], ha="center", va="center", fontweight="bold")
    _style_top_strip(ax_t, sem)
    add_panel_label(ax_t, "c", r"CoDigestionAmmonia-v0 (OOD): Free NH$_3$-N", tokens, x_letter=-0.16, y_pos=1.12, x_title=-0.02)

    y_lim_c = (0.0, 120.0)
    nh3_lim = 0.0065 * 14000.0
    ax.axhspan(0.0, nh3_lim, facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.65, zorder=0)
    ax.axhline(nh3_lim, color=sem["warning_loss"], ls="--", lw=0.95, alpha=0.85, zorder=1)
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        ct = ctrls_tok[ctrl]
        z = 5 if ctrl in ("SAC-Shield", "NMPC-Oracle") else 3
        _plot_traj_curve(ax, g["day"].to_numpy(), g["s_nh3"].to_numpy() * 14000.0, ctrl, ct, step_every=28, z=z)

    ax.annotate(
        "PI breaches (109 mg/L)",
        xy=(17.6, 109.4),
        xytext=(24.5, 111.5),
        fontsize=float(sz["micro_annotation_min"]),
        color=ctrls_tok["PI"]["color"],
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.24", lw=0.7, color=ctrls_tok["PI"]["color"]),
    )
    ax.text(59.0, 93.2, r"NH$_3$-N limit (91)", fontsize=6.8, color=sem["warning_loss"], ha="right", va="bottom")
    ax.text(59.0, 12.0, "MPC conservative", fontsize=6.8, color=ctrls_tok["MPC"]["color"], ha="right", va="bottom")
    ax.set_xlim(0, 60)
    ax.set_ylim(*y_lim_c)
    ax.set_ylabel(r"Free NH$_3$-N (mg N/L)", fontsize=float(sz["axis_label"]))
    ax.set_xlabel("Time (days)", fontsize=float(sz["axis_label"]))
    ax.grid(True, which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.75)

    _draw_marginal_strip(ax_m, d, "s_nh3", show_ctrls, ctrls_tok, sem, y_lim_c, scale=14000.0, safe_band=(0.0, nh3_lim), limit_lines=[nh3_lim])

    # =========================================================================
    # Quadrant d: DelayedVFA-v0 (OOD) — Shock + 48-60h lab assay diamonds + True pH
    # =========================================================================
    ax_t, ax, ax_m = make_quadrant(outer[1, 1])
    d = sub_ood[sub_ood["scenario"] == "DelayedVFA-v0"]

    cod_del = d_del.influent_seq[:240, 0] + d_del.influent_seq[:240, 6] + d_del.influent_seq[:240, 13] + d_del.influent_seq[:240, 15]
    ax_t.fill_between(
        t_edges, 0, np.append(cod_del, cod_del[-1]), step="post",
        color=sem["baseline_1_tint"], edgecolor=sem["baseline_1"], lw=0.75, zorder=2,
    )
    s_idx = np.where(d_del.vfa_sample_mask[:240])[0]
    arr_days = (s_idx + 1 + d_del.vfa_delay_steps[s_idx]) * 0.25
    arr_days = arr_days[arr_days <= 60.0]
    ax_t.scatter(arr_days, np.full_like(arr_days, 24.0), marker="D", s=10, color=sem["accent_secondary"], edgecolors="#FFFFFF", linewidths=0.35, zorder=4)
    ss_del = d[d["controller"] == "SAC-Shield"]
    intv_del = ss_del[ss_del["shield_intervened"] == 1]["day"].to_numpy() - 0.25
    if len(intv_del):
        ax_t.vlines(intv_del, 182, 214, color=sem["primary_proposed"], lw=0.75, alpha=0.85, zorder=3)
    ax_t.set_ylim(0, 228)
    ax_t.set_yticks([0, 150])
    ax_t.set_ylabel("COD$_{\\mathrm{shock}}$\n(kg/m$^3$)", fontsize=6.8, color=sem["ink_secondary"], labelpad=2, linespacing=1.32)
    ax_t.text(37.5, 118, "48–60 h\nVFA lag", fontsize=6.8, color=sem["accent_secondary"], ha="center", va="center", fontweight="bold", linespacing=1.08)
    _style_top_strip(ax_t, sem)
    add_panel_label(ax_t, "d", "DelayedVFA-v0 (OOD): True pH under 48–60 h lag", tokens, x_letter=-0.16, y_pos=1.12, x_title=-0.02)

    y_lim_d = (4.30, 7.65)
    ax.axhspan(6.60, 7.65, facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.65, zorder=0)
    ax.axhline(6.60, color=sem["warning_loss"], ls="--", lw=0.95, alpha=0.85, zorder=1)
    ax.axhline(4.50, color=sem["warning_loss"], ls=":", lw=0.85, alpha=0.75, zorder=1)
    for ctrl in show_ctrls:
        g = d[d["controller"] == ctrl]
        ct = ctrls_tok[ctrl]
        z = 5 if ctrl in ("SAC-Shield", "NMPC-Oracle") else (4 if ctrl == "PPO-Lag" else 3)
        _plot_traj_curve(ax, g["day"].to_numpy(), g["pH"].to_numpy(), ctrl, ct, step_every=28, z=z)

    # Exact CSV value: min pH = 4.4981 < 4.5 (resolves W08 arrow-coordinate precision!)
    ppolag_del = d[d["controller"] == "PPO-Lag"]
    term_del_day = float(ppolag_del["day"].iloc[-1])
    term_del_ph = float(ppolag_del["pH"].iloc[-1])
    ax.annotate(
        f"PPO-Lag crashes\n(day {term_del_day:.2f}, pH {term_del_ph:.3f})",
        xy=(term_del_day, term_del_ph),
        xytext=(34.0, 5.25),
        fontsize=float(sz["micro_annotation_min"]),
        color=ctrls_tok["PPO-Lag"]["color"],
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.12,
        arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.24", lw=0.75, color=ctrls_tok["PPO-Lag"]["color"]),
    )
    ax.text(59.0, 6.46, "pH limit (6.6)", fontsize=6.8, color=sem["warning_loss"], ha="right", va="top")
    ax.text(59.0, 4.56, "Souring crash (< 4.5)", fontsize=6.8, color=sem["warning_loss"], ha="right", va="bottom")
    ax.set_xlim(0, 60)
    ax.set_ylim(*y_lim_d)
    ax.set_ylabel("True reactor pH (-)", fontsize=float(sz["axis_label"]))
    ax.set_xlabel("Time (days)", fontsize=float(sz["axis_label"]))
    ax.grid(True, which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.75)

    _draw_marginal_strip(ax_m, d, "pH", show_ctrls, ctrls_tok, sem, y_lim_d, safe_band=(6.60, 7.65), limit_lines=[6.60])

    # Shared frameless bottom legend matching exact markers & linestyles!
    solid_rl_set = {"SAC", "PPO-Lag", "SAC-Shield"}
    handles = []
    for ctrl in show_ctrls:
        ct = ctrls_tok[ctrl]
        if ctrl in solid_rl_set:
            handles.append(
                Line2D(
                    [0], [0], color=ct["color"], ls=ct["linestyle"], lw=float(ct["linewidth"]) + 0.15,
                    marker=ct["marker"], markersize=4.6, markerfacecolor=ct["color"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45, label=ct["label"],
                )
            )
        else:
            handles.append(Line2D([0], [0], color=ct["color"], ls=ct["linestyle"], lw=float(ct["linewidth"]) + 0.15, label=ct["label"]))
    handles.append(Patch(facecolor=sem["safe_band"], edgecolor=sem["safe_line"], lw=0.6, label="Var. limit band"))
    handles.append(Line2D([0], [0], color=sem["primary_proposed"], lw=1.4, label="Shield active (top ticks)"))
    handles.append(Line2D([0], [0], marker="D", color="none", markerfacecolor=sem["accent_secondary"], markeredgecolor="#FFFFFF", markersize=4.8, label="Lab VFA arrival"))

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.50, -0.065),
        columnspacing=1.10,
        handletextpad=0.40,
        fontsize=float(sz["legend_label"]),
    )

    save_dual(fig, "fig5_trajectories", tokens)


if __name__ == "__main__":
    build_fig5()
