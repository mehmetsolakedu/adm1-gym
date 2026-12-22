#!/usr/bin/env python3
"""Printed Figure 2: Physical and numerical validation of ADM1-Gym v0.2.0 (Archetype G + D).

Reads steady-state and 100-day solver backend benchmarks from results/ alongside
v0.2.0 two-endpoint conservation (5.90e-16) and main-archive zero-fault counts
(0 / 6,333,672 steps) from results_v1_5/ (aligned with Table 2).
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from plot_common import (
    MM_TO_IN,
    RESULTS_DIR,
    add_panel_label,
    apply_editorial_style,
    format_state_label,
    load_tokens,
    save_dual,
)


def build_fig2() -> None:
    tokens = load_tokens()
    apply_editorial_style(tokens)

    sem = tokens["palette"]["semantic"]
    solvers = tokens["palette"]["solver_backends"]
    sz = tokens["typography"]["sizes_pt"]
    st = tokens["strokes_and_layout"]

    ss_df = pd.read_csv(RESULTS_DIR / "validation_bsm2_steady_state.csv")
    be_df = pd.read_csv(RESULTS_DIR / "validation_solver_backends.csv")
    with (RESULTS_DIR / "validation_report.json").open("r", encoding="utf-8") as fh:
        val_rep = json.load(fh)

    w_in = 180.0 * MM_TO_IN
    h_in = 80.0 * MM_TO_IN
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(w_in, h_in), gridspec_kw={"width_ratios": [1.02, 1.08], "wspace": 0.40}
    )

    # =========================================================================
    # Panel a: Cleveland dot-and-stem of top-12 of 38 BSM2 steady-state errors
    # =========================================================================
    top12 = ss_df.sort_values("abs_err_sdirk4", ascending=False).head(12).reset_index(drop=True)
    rem26 = ss_df.sort_values("abs_err_sdirk4", ascending=False).iloc[12:]
    max_rem = float(rem26["abs_err_sdirk4"].max())
    assert max_rem < 1.2e-8, f"Expected remaining 26 states < 1.2e-8, got {max_rem}"

    x_min = 6.5e-9
    x_max = 2.4e-5
    y_pos = np.arange(len(top12))

    ax1.axvspan(x_min, 1.0e-5, facecolor=sem["safe_band"], edgecolor="none", lw=0, alpha=0.55, zorder=0)
    ax1.axvline(1.0e-5, color=sem["baseline_1"], ls="--", lw=1.05, zorder=2)

    c_sdirk = solvers["numba_sdirk4"]["color"]
    errs = top12["abs_err_sdirk4"].to_numpy()
    for i, err in enumerate(errs):
        ax1.plot([x_min, err], [i, i], color=c_sdirk, lw=1.65, alpha=0.50, solid_capstyle="round", zorder=3)
    ax1.scatter(
        errs,
        y_pos,
        s=38,
        color=c_sdirk,
        edgecolor=st["marker_edge_color"],
        linewidth=0.7,
        zorder=4,
    )

    ax1.text(
        float(errs[0]) * 1.25,
        0.10,
        "max\n" + r"$7.64 \times 10^{-7}$",
        fontsize=float(sz["micro_annotation_min"]),
        fontweight="bold",
        color=c_sdirk,
        va="center",
        ha="left",
        linespacing=1.10,
    )

    ax1.text(
        1.0e-5 * 0.80,
        3.2,
        r"$10^{-5}$ ref.",
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["baseline_1"],
        ha="right",
        va="center",
        rotation=90,
        fontweight="bold",
    )

    # Publication math notation in verification summary (strictly verified against v0.2.0 artifacts)
    backend_diff = float(val_rep["steady_state"]["max_backend_diff_200d"])
    v15_dir = RESULTS_DIR.parent / "results_v1_5"
    p09_rows = json.loads((v15_dir / "p09_conservation_ALL_shard0of8.json").read_text(encoding="utf-8"))
    p09_ref = [r for r in p09_rows if r["n_sub"] == 10][0]
    facts = json.loads((v15_dir / "manuscript_verified_facts.json").read_text(encoding="utf-8"))
    inst_cod = float(p09_ref["max_inst_cod_rel_err"])
    int_cod_pct = float(p09_ref["integral_cod_rel_err_pct"])
    tot_steps = int(facts["total_eval_steps"])
    tot_fails = int(facts["total_solver_failures"])
    assert abs(backend_diff - 2.31637e-12) < 1e-14

    summary_lines = [
        r"26 other states: $< 1.2 \times 10^{-8}$",
        r"Backend diff.: $2.32 \times 10^{-12}$",
        f"COD inst. (2-endpt): ${inst_cod/1e-16:.2f} \\times 10^{{-16}}$",
        f"COD 20 d (ref.): {int_cod_pct:.4f}%",
        f"Fails: {tot_fails} / {tot_steps:,} steps",
    ]
    ax1.plot([0.195, 0.195], [0.05, 0.44], transform=ax1.transAxes, color=c_sdirk, lw=1.75)
    ax1.text(
        0.220,
        0.245,
        "\n".join(summary_lines),
        transform=ax1.transAxes,
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["ink_primary"],
        va="center",
        ha="left",
        linespacing=1.30,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(len(top12) - 0.35, -0.75)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([format_state_label(s) for s in top12["state"]], fontsize=float(sz["tick_label"]))
    ax1.set_xticks([1e-8, 1e-7, 1e-6, 1e-5])
    ax1.set_xlabel("Absolute error vs BSM2 steady state", fontsize=float(sz["axis_label"]))
    ax1.grid(axis="x", which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.8)
    # Hide gray gridline directly behind orange 10^-5 dashed line so only one crisp line shows
    ax1.xaxis.get_gridlines()[3].set_visible(False)
    add_panel_label(ax1, "a", "BSM2 200-day steady-state error (top 12 of 38)", tokens, x_letter=-0.18, y_pos=1.04, x_title=-0.04)

    # =========================================================================
    # Panel b: 100-day (400-step) dynamic solver speed vs accuracy Pareto
    # =========================================================================
    x2_min, x2_max = 95.0, 23000.0
    y2_min, y2_max = 8.0e-8, 5.5e-5

    pareto_patch = patches.Rectangle(
        (x2_min, y2_min),
        340.0 - x2_min,
        1.45e-6 - y2_min,
        facecolor=sem["safe_band"],
        edgecolor="none",
        alpha=0.65,
        zorder=0,
    )
    ax2.add_patch(pareto_patch)
    ax2.text(
        108.0,
        1.10e-7,
        "Faster & more accurate",
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["primary_proposed"],
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    gold_ms = float(val_rep["dynamic_and_cod"]["gold_radau_1e10_100d_ms"])
    sp_gold = float(val_rep["dynamic_and_cod"]["speedup_sdirk4_vs_gold_radau"])
    ax2.axvline(gold_ms, color=sem["ink_muted"], ls=":", lw=1.05, zorder=1)
    ax2.text(
        gold_ms * 1.12,
        2.8e-5,
        f"Gold Radau\n($10^{{-10}}$, {gold_ms/1000:.1f} s)\n{sp_gold:.1f}$\\times$ slower",
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["ink_secondary"],
        ha="left",
        va="top",
        linespacing=1.20,
    )

    coords = {}
    for _, row in be_df.iterrows():
        b = str(row["backend"])
        coords[b] = (float(row["episode_100d_ms"]), float(row["max_rel_err_vs_gold"]), float(row["speedup_vs_bdf"]))

    x_s, y_s, sp_bdf = coords["numba_sdirk4"]
    x_r, y_r, _ = coords["scipy_radau"]
    x_b, y_b, _ = coords["scipy_bdf"]
    x_l, y_l, _ = coords["scipy_lsoda"]
    sp_radau = x_r / x_s  # 9.9086 -> 9.91x

    # Horizontal bracket between Numba SDIRK4(3) and SciPy Radau (9.91x faster, matched accuracy)
    y_br = 3.2e-7
    ax2.plot([x_s, x_s, x_r, x_r], [y_s * 0.72, y_br, y_br, y_r * 0.72], color=sem["primary_proposed"], lw=0.85, ls="-", alpha=0.85, zorder=2)
    ax2.text(
        np.sqrt(x_s * x_r) * 1.25,
        y_br * 0.84,
        f"{sp_radau:.2f}$\\times$ faster at matched tolerances",
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["primary_proposed"],
        fontweight="bold",
        ha="center",
        va="top",
    )

    # Diagonal arrow SDIRK4 <- SciPy BDF (8.91x faster, 7.1x lower error)
    ax2.annotate(
        "",
        xy=(x_s * 1.26, y_s * 1.24),
        xytext=(x_b * 0.82, y_b * 0.84),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=0.95, ls="--", color=sem["baseline_2"], alpha=0.85),
        zorder=2,
    )
    # Cleanly nudged above 10^-6 gridline so no gridline passes through "(7.1x lower err.)"
    ax2.text(
        np.sqrt(x_s * x_b) * 1.15,
        1.12e-6,
        f"{sp_bdf:.2f}$\\times$ vs BDF\n(7.1$\\times$ lower err.)",
        fontsize=float(sz["micro_annotation_min"]),
        color=sem["baseline_2"],
        ha="left",
        va="bottom",
        linespacing=1.15,
    )

    # Compact 3-line Numba label strictly LEFT of the dashed BDF arrow (generous clearance!)
    label_layout = {
        "numba_sdirk4": (106.0, 2.75e-6, "left", "bottom", f"Numba SDIRK4(3)\n{x_s:.0f} ms\n(0.43 ms/step)"),
        "scipy_bdf":    (x_b * 0.80, y_b * 2.25, "right", "bottom", f"SciPy BDF\n{x_b:,.0f} ms"),
        "scipy_radau":  (x_r * 1.32, y_r * 0.96, "left", "center", f"SciPy Radau\n{x_r:,.0f} ms"),
        "scipy_lsoda":  (x_l * 0.92, y_l * 2.15, "center", "bottom", f"SciPy LSODA\n{x_l:,.0f} ms"),
    }

    for b, (xv, yv, _) in coords.items():
        bst = solvers[b]
        ms = 82 if b == "numba_sdirk4" else 58
        ax2.scatter(
            xv,
            yv,
            s=ms,
            color=bst["color"],
            marker=bst["marker"],
            edgecolor=st["marker_edge_color"],
            linewidth=0.85,
            zorder=5 if b == "numba_sdirk4" else 4,
        )
        if b == "numba_sdirk4":
            ax2.scatter(xv, yv, s=155, facecolors="none", edgecolors=bst["color"], linewidth=0.9, alpha=0.55, zorder=4)

        tx, ty, ha, va, lbl = label_layout[b]
        ax2.annotate(
            lbl,
            xy=(xv, yv),
            xytext=(tx, ty),
            fontsize=float(sz["direct_annotation"]),
            fontweight="bold" if b == "numba_sdirk4" else "normal",
            color=bst["color"] if b == "numba_sdirk4" else sem["ink_primary"],
            ha=ha,
            va=va,
            linespacing=1.15,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=sem["ink_muted"], shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(x2_min, x2_max)
    ax2.set_ylim(y2_min, y2_max)
    ax2.set_xlabel("100-day (400-step) wall time (ms, log scale)", fontsize=float(sz["axis_label"]))
    ax2.set_ylabel(r"Max rel. error vs gold Radau ($10^{-10}$)", fontsize=float(sz["axis_label"]))
    ax2.grid(True, which="major", ls="-", color=sem["grid_hairline"], lw=float(st["grid_hairline_pt"]), alpha=0.8)
    add_panel_label(ax2, "b", "Dynamic solver speed–accuracy Pareto", tokens, x_letter=-0.16, y_pos=1.04, x_title=-0.03)

    save_dual(fig, "fig2_validation", tokens)


if __name__ == "__main__":
    build_fig2()
