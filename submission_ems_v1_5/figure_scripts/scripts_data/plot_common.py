#!/usr/bin/env python3
"""Shared design-token loader and publication plotting utilities for standalone v0.2.0 data figures.

Resolves paths relative to the repository root:
  - Design tokens: submission_ems_v1_5/figure_scripts/design_tokens.json
  - Validation & archival trajectory inputs: results/ (and results_v1_5/ in make_fig2_validation.py)
  - Rendered print outputs: submission_ems_v1_5/figures/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"
WORK_DIR = Path(__file__).resolve().parents[2]
FIGURES_MASTER = WORK_DIR / "figure_scripts"
TOKENS_PATH = FIGURES_MASTER / "design_tokens.json"
FINAL_PRINT_DIR = WORK_DIR / "figures"

MM_TO_IN = 1.0 / 25.4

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

STATE_MATH_LABELS = {
    "X_I": r"$X_{\mathrm{I}}$",
    "S_bu": r"$S_{\mathrm{bu}}$",
    "S_bu_ion": r"$S_{\mathrm{bu}^-}$",
    "S_va": r"$S_{\mathrm{va}}$",
    "S_va_ion": r"$S_{\mathrm{va}^-}$",
    "S_I": r"$S_{\mathrm{I}}$",
    "X_c4": r"$X_{\mathrm{c4}}$",
    "S_ac": r"$S_{\mathrm{ac}}$",
    "S_ac_ion": r"$S_{\mathrm{ac}^-}$",
    "X_ac": r"$X_{\mathrm{ac}}$",
    "S_gas_ch4": r"$S_{\mathrm{gas,CH_4}}$",
    "X_h2": r"$X_{\mathrm{h2}}$",
    "S_IN": r"$S_{\mathrm{IN}}$",
    "S_nh4_ion": r"$S_{\mathrm{NH_4}^+}$",
    "X_pro": r"$X_{\mathrm{pro}}$",
    "S_IC": r"$S_{\mathrm{IC}}$",
    "S_hco3_ion": r"$S_{\mathrm{HCO_3}^-}$",
    "X_xc": r"$X_{\mathrm{xc}}$",
    "X_fa": r"$X_{\mathrm{fa}}$",
    "S_fa": r"$S_{\mathrm{fa}}$",
    "X_aa": r"$X_{\mathrm{aa}}$",
    "S_ch4": r"$S_{\mathrm{CH_4}}$",
    "X_su": r"$X_{\mathrm{su}}$",
    "S_nh3": r"$S_{\mathrm{NH_3}}$",
    "S_pro_ion": r"$S_{\mathrm{pro}^-}$",
    "S_pro": r"$S_{\mathrm{pro}}$",
    "S_gas_co2": r"$S_{\mathrm{gas,CO_2}}$",
    "S_co2": r"$S_{\mathrm{CO_2}}$",
    "X_li": r"$X_{\mathrm{li}}$",
    "X_pr": r"$X_{\mathrm{pr}}$",
    "X_ch": r"$X_{\mathrm{ch}}$",
    "S_aa": r"$S_{\mathrm{aa}}$",
    "S_su": r"$S_{\mathrm{su}}$",
    "S_gas_h2": r"$S_{\mathrm{gas,H_2}}$",
    "S_h2": r"$S_{\mathrm{H_2}}$",
    "S_H_ion": r"$S_{\mathrm{H}^+}$",
    "S_cat": r"$S_{\mathrm{cat}}$",
    "S_an": r"$S_{\mathrm{an}}$",
}


def load_tokens() -> dict[str, Any]:
    with TOKENS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def apply_editorial_style(tokens: dict[str, Any]) -> None:
    """Apply Nature / Computers & Chemical Engineering rcParams strictly from design_tokens.json."""
    sem = tokens["palette"]["semantic"]
    typo = tokens["typography"]
    sz = typo["sizes_pt"]
    st = tokens["strokes_and_layout"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": typo["font_family_mpl"],
        "mathtext.fontset": typo["mathtext_fontset"],
        "mathtext.default": "regular",
        "pdf.fonttype": int(typo["pdf_fonttype"]),
        "ps.fonttype": int(typo["ps_fonttype"]),
        "font.size": float(sz["axis_label"]),
        "axes.titlesize": float(sz["panel_title"]),
        "axes.labelsize": float(sz["axis_label"]),
        "xtick.labelsize": float(sz["tick_label"]),
        "ytick.labelsize": float(sz["tick_label"]),
        "legend.fontsize": float(sz["legend_label"]),
        "figure.facecolor": sem["canvas_bg"],
        "axes.facecolor": sem["canvas_bg"],
        "savefig.facecolor": sem["canvas_bg"],
        "savefig.edgecolor": sem["canvas_bg"],
        "axes.edgecolor": sem["ink_primary"],
        "axes.labelcolor": sem["ink_primary"],
        "text.color": sem["ink_primary"],
        "xtick.color": sem["ink_secondary"],
        "ytick.color": sem["ink_secondary"],
        "axes.linewidth": float(st["axis_spine_pt"]),
        "xtick.major.width": float(st["axis_spine_pt"]),
        "ytick.major.width": float(st["axis_spine_pt"]),
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "axes.spines.top": not bool(st["despine_top_right"]),
        "axes.spines.right": not bool(st["despine_top_right"]),
        "grid.color": sem["grid_hairline"],
        "grid.linewidth": float(st["grid_hairline_pt"]),
        "grid.alpha": float(st["grid_alpha"]),
        "legend.frameon": bool(st["legend_frameon"]),
        "figure.dpi": 150,
    })


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    title: str | None,
    tokens: dict[str, Any],
    x_letter: float = -0.11,
    y_pos: float = 1.05,
    x_title: float = 0.0,
) -> None:
    """Place bold lowercase Nature-style panel tag ('a', 'b', ...) and optional crisp title."""
    sz = tokens["typography"]["sizes_pt"]
    ink = tokens["palette"]["semantic"]["ink_primary"]
    ax.text(
        x_letter,
        y_pos,
        letter,
        transform=ax.transAxes,
        fontsize=float(sz["panel_label"]),
        fontweight="bold",
        color=ink,
        ha="left",
        va="bottom",
    )
    if title:
        ax.text(
            x_title,
            y_pos,
            title,
            transform=ax.transAxes,
            fontsize=float(sz["panel_title"]),
            fontweight="bold",
            color=ink,
            ha="left",
            va="bottom",
        )


def save_dual(fig: plt.Figure, stem: str, tokens: dict[str, Any], pad_in: float | None = None) -> tuple[Path, Path]:
    """Save vector PDF (Type 42) + >=450 DPI pure RGB PNG with safe white outer margin."""
    FINAL_PRINT_DIR.mkdir(parents=True, exist_ok=True)
    dpi = int(tokens["journal_profile"]["target_raster_dpi"])
    pad = float(tokens["strokes_and_layout"]["outer_margin_in"]) if pad_in is None else float(pad_in)
    pad = max(pad, 0.09)
    bg = tokens["palette"]["semantic"]["canvas_bg"]

    pdf_path = FINAL_PRINT_DIR / f"{stem}.pdf"
    png_path = FINAL_PRINT_DIR / f"{stem}.png"

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=pad, facecolor=bg)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=pad, facecolor=bg)
    plt.close(fig)

    # Guarantee pure 24-bit RGB PNG (no alpha channel) with explicit DPI metadata
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, format="PNG", dpi=(dpi, dpi), optimize=True)
        w, h = rgb.size
    print(f"[saved] {stem}: PDF + RGB PNG ({w}x{h}px @ {dpi} DPI)")
    return pdf_path, png_path


def format_state_label(raw_state: str) -> str:
    return STATE_MATH_LABELS.get(raw_state, raw_state)


def safe_jitter(values: np.ndarray, scale: float = 0.045) -> np.ndarray:
    """Deterministic small horizontal jitter separating near-identical points symmetrically."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=float)
    order = np.argsort(values, kind="mergesort")
    offsets = np.linspace(-scale, scale, n)
    # Alternate pattern for visual symmetry (center, -1, +1, -2, +2)
    sym_idx = []
    mid = n // 2
    sym_idx.append(mid)
    for d in range(1, n):
        if mid - d >= 0:
            sym_idx.append(mid - d)
        if mid + d < n:
            sym_idx.append(mid + d)
    out = np.zeros(n, dtype=float)
    for rank, orig_i in enumerate(order):
        out[orig_i] = offsets[sym_idx[rank]]
    return out
