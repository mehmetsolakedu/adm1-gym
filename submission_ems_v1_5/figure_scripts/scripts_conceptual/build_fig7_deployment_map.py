#!/usr/bin/env python3
"""Build printed Fig. 8 (asset fig7_deployment_decision_map: Empirical Controller Trade-Off & Safety-Reporting Map — v0.2.0).

Design and provenance notes:
  - Uses 'OBSERVED TRADE-OFF' instead of subjective 'FAVORED PARADIGM'.
  - OLRShock-v0 shows PI (& MPC) as the only realistic controllers meeting exact <= 2.0% OOD safety,
    while noting SAC-Shield (2.1%, 0% crash) separately from collapsing unshielded RL.
  - DelayedVFA-v0 explicitly notes 'No realistic controller <= 2.0% OOD' alongside MPC vs SAC-Shield trade-off.
  - CoDigestionAmmonia-v0 highlights the 200k Safe-RL leadership (PPO-Lag-FixCost & PPO-Lag overtaking SAC-Shield).
  - Every displayed experimental metric (eval_ood_v15_final & eval_id deltas) is computed dynamically from
    results_v1_5/benchmark_summary_v1_5.csv and results_v1_5/flexbiogas_lp_ALL_shard0of8.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from render_svg_figure import load_tokens, render_html_to_print

ROOT = Path(__file__).resolve().parents[3]
SUM_CSV = ROOT / "results_v1_5" / "benchmark_summary_v1_5.csv"
LP_JSON = ROOT / "results_v1_5" / "flexbiogas_lp_ALL_shard0of8.json"


def _v(df: pd.DataFrame, scen: str, split: str, ctrl: str, col: str) -> float:
    return float(
        df[(df["scenario"] == scen) & (df["split"] == split) & (df["controller"] == ctrl)][col].iloc[0]
    )


def build_fig7() -> None:
    tok = load_tokens()
    sem = tok["palette"]["semantic"]
    ctrl = tok["palette"]["controllers"]
    font_css = tok["typography"]["font_family_css"]

    df = pd.read_csv(SUM_CSV)
    lp = json.loads(LP_JSON.read_text(encoding="utf-8"))
    sp = "eval_ood_v15_final"

    flex_pi_ood = _v(df, "FlexBiogas-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    flex_pi_viol = _v(df, "FlexBiogas-v0", sp, "PI", "violation_rate_pct_exact")
    flex_mpc_ood = _v(df, "FlexBiogas-v0", sp, "MPC", "net_profit_eur_mean") / 1000.0
    flex_mpc_viol = _v(df, "FlexBiogas-v0", sp, "MPC", "violation_rate_pct_exact")
    flex_lp = float(lp[sp]["mean_replay_profit_keur"])
    flex_safe_rl_profs = [
        _v(df, "FlexBiogas-v0", sp, c, "net_profit_eur_mean") / 1000.0
        for c in ("PPO-Lag@200k", "PPO-Lag-FixCost@200k", "SAC-Shield@200k")
    ]
    flex_rl_lo, flex_rl_hi = min(flex_safe_rl_profs), max(flex_safe_rl_profs)
    flex_intv = _v(df, "FlexBiogas-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    flex_raw_viol = _v(df, "FlexBiogas-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    flex_raw_crash = _v(df, "FlexBiogas-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0

    codig_pi_ood = _v(df, "CoDigestionAmmonia-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    codig_lag_ood = _v(df, "CoDigestionAmmonia-v0", sp, "PPO-Lag@200k", "net_profit_eur_mean") / 1000.0
    codig_fix_ood = _v(df, "CoDigestionAmmonia-v0", sp, "PPO-Lag-FixCost@200k", "net_profit_eur_mean") / 1000.0
    codig_fix_viol = _v(df, "CoDigestionAmmonia-v0", sp, "PPO-Lag-FixCost@200k", "violation_rate_pct_exact")
    codig_sh_ood = _v(df, "CoDigestionAmmonia-v0", sp, "SAC-Shield@200k", "net_profit_eur_mean") / 1000.0
    codig_sh_viol = _v(df, "CoDigestionAmmonia-v0", sp, "SAC-Shield@200k", "violation_rate_pct_exact")
    codig_sh_viol_str = "&lt;0.01%" if 0.0 < codig_sh_viol < 0.01 else f"{codig_sh_viol:.2f}%"
    codig_gain_lo = 100.0 * (codig_sh_ood - codig_pi_ood) / codig_pi_ood
    codig_gain_hi = 100.0 * (codig_fix_ood - codig_pi_ood) / codig_pi_ood
    codig_safe_crash = max(
        _v(df, "CoDigestionAmmonia-v0", sp, c, "crashed_mean") * 100.0
        for c in ("PPO-Lag@200k", "PPO-Lag-FixCost@200k", "SAC-Shield@200k")
    )
    codig_raw_viol = _v(df, "CoDigestionAmmonia-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    codig_raw_crash = _v(df, "CoDigestionAmmonia-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0
    codig_intv = _v(df, "CoDigestionAmmonia-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    codig_mpc_crash = _v(df, "CoDigestionAmmonia-v0", sp, "MPC", "crashed_mean") * 100.0

    olr_pi_ood = _v(df, "OLRShock-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    olr_pi_viol = _v(df, "OLRShock-v0", sp, "PI", "violation_rate_pct_exact")
    olr_pi_crash = _v(df, "OLRShock-v0", sp, "PI", "crashed_mean") * 100.0
    olr_sh_ood = _v(df, "OLRShock-v0", sp, "SAC-Shield@200k", "net_profit_eur_mean") / 1000.0
    olr_sh_viol = _v(df, "OLRShock-v0", sp, "SAC-Shield@200k", "violation_rate_pct_exact")
    olr_sh_crash = _v(df, "OLRShock-v0", sp, "SAC-Shield@200k", "crashed_mean") * 100.0
    olr_lag_cr_lo = _v(df, "OLRShock-v0", sp, "PPO-Lag@200k", "crashed_mean") * 100.0
    olr_lag_cr_hi = _v(df, "OLRShock-v0", sp, "PPO-Lag-FixCost@200k", "crashed_mean") * 100.0
    olr_intv = _v(df, "OLRShock-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    olr_raw_viol = _v(df, "OLRShock-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    olr_raw_crash = _v(df, "OLRShock-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0

    del_sh_ood = _v(df, "DelayedVFA-v0", sp, "SAC-Shield@200k", "net_profit_eur_mean") / 1000.0
    del_sh_viol = _v(df, "DelayedVFA-v0", sp, "SAC-Shield@200k", "violation_rate_pct_exact")
    del_mpc_ood = _v(df, "DelayedVFA-v0", sp, "MPC", "net_profit_eur_mean") / 1000.0
    del_mpc_viol = _v(df, "DelayedVFA-v0", sp, "MPC", "violation_rate_pct_exact")
    del_mpc_crash = _v(df, "DelayedVFA-v0", sp, "MPC", "crashed_mean") * 100.0
    del_pi_ood = _v(df, "DelayedVFA-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    del_unshld_mem_min_crash = min(
        _v(df, "DelayedVFA-v0", sp, c, "crashed_mean") * 100.0
        for c in ("PPO-Lag-FS11@200k", "PPO-Lag-FS20@200k", "RecurrentPPO@200k")
    )
    del_intv = _v(df, "DelayedVFA-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    del_raw_viol = _v(df, "DelayedVFA-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    del_raw_crash = _v(df, "DelayedVFA-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0

    # ID -> OOD intervention deltas for Panel b Box 2
    olr_intv_id = _v(df, "OLRShock-v0", "eval_id", "SAC-Shield@200k", "shield_intervention_pct_mean")
    del_intv_id = _v(df, "DelayedVFA-v0", "eval_id", "SAC-Shield@200k", "shield_intervention_pct_mean")
    d_olr_intv = olr_intv - olr_intv_id
    d_del_intv = del_intv - del_intv_id

    bar_x0 = 760.0
    bar_w = 166.0

    def intv_w(pct: float) -> float:
        return round((pct / 60.0) * bar_w, 1)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: 180mm 112.24mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    width: 180mm;
    height: 112.24mm;
    margin: 0;
    padding: 0;
    overflow: hidden;
    background: {sem["canvas_bg"]};
    font-family: {font_css};
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  svg {{
    display: block;
    width: 180mm;
    height: 112.24mm;
  }}
  .panel-tag {{
    font-size: 21px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .sec-title {{
    font-size: 16.5px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .col-hdr {{
    font-size: 13.8px;
    font-weight: 700;
    fill: {sem["ink_secondary"]};
  }}
  .row-title {{
    font-size: 14.5px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .body-txt {{
    font-size: 14.0px;
    font-weight: 400;
    fill: {sem["ink_secondary"]};
  }}
  .body-dark {{
    font-size: 14.0px;
    font-weight: 600;
    fill: {sem["ink_primary"]};
  }}
  .pill-txt {{
    font-size: 13.8px;
    font-weight: 700;
  }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 636" width="180mm" height="112.24mm">
  <defs>
    <filter id="cardSh" x="-2%" y="-4%" width="104%" height="112%">
      <feDropShadow dx="0" dy="1.2" stdDeviation="1.6" flood-color="#1A202C" flood-opacity="0.05" />
    </filter>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['ink_primary']}" />
    </marker>
  </defs>

  <rect x="0" y="0" width="1020" height="636" fill="{sem['canvas_bg']}" />

  <!-- PANEL a -->
  <text x="18" y="32" class="panel-tag">a</text>
  <text x="38" y="32" class="sec-title">Empirical Controller Trade-Offs &amp; Shield Workload on Held-Out OOD-v1.5 (200k, n = 30 ep)</text>
  <line x1="18" y1="40" x2="1002" y2="40" stroke="{sem['baseline_2']}" stroke-width="1.8" />

  <rect x="18" y="48" width="984" height="24" rx="4" fill="{sem['surface_muted']}" />
  <text x="34" y="65" class="col-hdr">REGIME &amp; DOMINANT PHYSICS</text>
  <text x="316" y="65" class="col-hdr">OBSERVED TRADE-OFF</text>
  <text x="522" y="65" class="col-hdr">MEASURED OOD-v1.5 ANCHOR</text>
  <text x="760" y="65" class="col-hdr">OOD SHIELD INTV (0–60%) &amp; RISK</text>

  <!-- ROW 1: FlexBiogas-v0 -->
  <g filter="url(#cardSh)">
    <rect x="18" y="78" width="984" height="80" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.1" />
    <rect x="18" y="78" width="6" height="80" rx="3" fill="{ctrl['MPC']['color']}" />
  </g>
  <rect x="32" y="94" width="34" height="46" rx="5" fill="{sem['accent_amber_tint']}" />
  <rect x="37" y="121" width="6" height="12" fill="#B4690E" />
  <rect x="46" y="106" width="6" height="27" fill="#D55E00" />
  <rect x="55" y="114" width="6" height="19" fill="#1D4E89" />

  <text x="74" y="102" class="row-title">1. Forecast Gas Storage</text>
  <text x="74" y="123" class="body-txt">FlexBiogas-v0 · 24 h tariff</text>
  <text x="74" y="144" class="body-txt">Near-linear SOC dynamics</text>

  <rect x="316" y="92" width="60" height="25" rx="4" fill="{ctrl['PI']['color']}" />
  <rect x="325" y="100.5" width="7.5" height="7.5" fill="#FFFFFF" />
  <text x="352" y="109.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PI</text>

  <rect x="384" y="92" width="74" height="25" rx="4" fill="{ctrl['MPC']['color']}" />
  <polygon points="396,99 401,104.5 396,110 391,104.5" fill="#FFFFFF" />
  <text x="428" y="109.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">MPC</text>
  <text x="316" y="140" class="body-txt">Structured dispatch leads (≤2%)</text>

  <text x="522" y="102" class="body-dark">PI: {flex_pi_ood:.1f} k€ ({flex_pi_viol:.2f}% viol)</text>
  <text x="522" y="123" class="body-dark">MPC: {flex_mpc_ood:.1f} k€ ({flex_mpc_viol:.2f}% viol)</text>
  <text x="522" y="144" class="body-txt">Fixed-Feed LP ceiling: {flex_lp:.1f} k€</text>

  <rect x="{bar_x0}" y="92" width="{bar_w}" height="15" rx="3" fill="{sem['surface_muted']}" />
  <rect x="{bar_x0}" y="92" width="{intv_w(flex_intv)}" height="15" rx="3" fill="{ctrl['MPC']['color']}" />
  <line x1="{bar_x0 + intv_w(20)}" y1="92" x2="{bar_x0 + intv_w(20)}" y2="107" stroke="#FFFFFF" stroke-width="1.2" />
  <line x1="{bar_x0 + intv_w(40)}" y1="92" x2="{bar_x0 + intv_w(40)}" y2="107" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{bar_x0 + bar_w + 8}" y="104.5" class="body-dark" fill="{ctrl['MPC']['color']}">{flex_intv:.1f}%</text>
  <text x="760" y="126" class="body-dark" fill="{sem['baseline_2']}">200k Safe-RL: {flex_rl_lo:.1f}–{flex_rl_hi:.1f} k€</text>
  <text x="760" y="145" class="body-txt">Raw OOD {flex_raw_viol:.1f}% viol · {flex_raw_crash:.0f}% crash</text>

  <!-- ROW 2: CoDigestionAmmonia-v0 -->
  <g filter="url(#cardSh)">
    <rect x="18" y="166" width="984" height="80" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.1" />
    <rect x="18" y="166" width="6" height="80" rx="3" fill="{ctrl['SAC-Shield']['color']}" />
  </g>
  <rect x="32" y="182" width="34" height="46" rx="5" fill="{sem['primary_proposed_tint']}" />
  <circle cx="43" cy="199" r="5.5" fill="{sem['baseline_2']}" />
  <circle cx="55" cy="211" r="5.5" fill="{sem['primary_proposed']}" />
  <line x1="47" y1="203" x2="51" y2="207" stroke="{sem['ink_primary']}" stroke-width="1.5" />

  <text x="74" y="190" class="row-title">2. Nonlinear Dual Inhibition</text>
  <text x="74" y="211" class="body-txt">CoDigestionAmmonia-v0</text>
  <text x="74" y="232" class="body-txt">Coupled free-NH₃ vs VFA (N/C)</text>

  <rect x="316" y="180" width="92" height="25" rx="4" fill="#0072B2" />
  <text x="362" y="197.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PPO-Lag</text>

  <rect x="414" y="180" width="100" height="25" rx="4" fill="{ctrl['SAC-Shield']['color']}" />
  <circle cx="424" cy="192.5" r="3.8" fill="#FFFFFF" />
  <text x="470" y="197.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC-Shield</text>
  <text x="316" y="228" class="body-txt">Safe-RL +{codig_gain_lo:.0f}–{codig_gain_hi:.0f}% vs PI (≤2%)</text>

  <text x="522" y="190" class="body-dark">Lag/FixCost: {codig_lag_ood:.1f}–{codig_fix_ood:.1f} k€ ({codig_fix_viol:.1f}%)</text>
  <text x="522" y="211" class="body-dark">SAC-Shield: {codig_sh_ood:.1f} k€ ({codig_sh_viol_str})</text>
  <text x="522" y="232" class="body-txt">{codig_safe_crash:.0f}% crash (MPC P02: {codig_mpc_crash:.1f}% crash)</text>

  <rect x="{bar_x0}" y="180" width="{bar_w}" height="15" rx="3" fill="{sem['surface_muted']}" />
  <rect x="{bar_x0}" y="180" width="{intv_w(codig_intv)}" height="15" rx="3" fill="{ctrl['SAC-Shield']['color']}" />
  <line x1="{bar_x0 + intv_w(20)}" y1="180" x2="{bar_x0 + intv_w(20)}" y2="195" stroke="#FFFFFF" stroke-width="1.2" />
  <line x1="{bar_x0 + intv_w(40)}" y1="180" x2="{bar_x0 + intv_w(40)}" y2="195" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{bar_x0 + bar_w + 8}" y="192.5" class="body-dark" fill="{ctrl['SAC-Shield']['color']}">{codig_intv:.1f}%</text>
  <text x="760" y="214" class="body-dark" fill="{sem['primary_proposed']}">Strong policy generalization</text>
  <text x="760" y="233" class="body-txt">Raw OOD {codig_raw_viol:.1f}% viol · {codig_raw_crash:.0f}% crash</text>

  <!-- ROW 3: OLRShock-v0 -->
  <g filter="url(#cardSh)">
    <rect x="18" y="254" width="984" height="80" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.1" />
    <rect x="18" y="254" width="6" height="80" rx="3" fill="{sem['baseline_1']}" />
  </g>
  <rect x="32" y="270" width="34" height="46" rx="5" fill="{sem['warning_loss_tint']}" />
  <polyline points="36,304 42,304 46,280 51,304 56,287 62,304" fill="none" stroke="{sem['warning_loss']}" stroke-width="2.0" />

  <text x="74" y="278" class="row-title">3. Severe Acidic Surges</text>
  <text x="74" y="299" class="body-txt">OLRShock-v0 · 3 OOD pulses</text>
  <text x="74" y="320" class="body-txt">Rapid VFA surge (pH &lt; 4.5)</text>

  <rect x="316" y="268" width="60" height="25" rx="4" fill="{ctrl['PI']['color']}" />
  <rect x="325" y="276.5" width="7.5" height="7.5" fill="#FFFFFF" />
  <text x="352" y="285.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PI</text>

  <rect x="384" y="268" width="74" height="25" rx="4" fill="{ctrl['MPC']['color']}" />
  <polygon points="396,275 401,280.5 396,286 391,280.5" fill="#FFFFFF" />
  <text x="428" y="285.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">MPC</text>
  <text x="316" y="316" class="body-txt">PI top profit &amp; lowest viol (≤2%)</text>

  <text x="522" y="278" class="body-dark">PI: {olr_pi_ood:.1f} k€ ({olr_pi_viol:.1f}%, {olr_pi_crash:.0f}% crash)</text>
  <text x="522" y="299" class="body-dark">SAC-Shield: {olr_sh_ood:.1f} k€ ({olr_sh_viol:.1f}%)</text>
  <text x="522" y="320" class="body-txt">{olr_sh_crash:.0f}% crash vs {olr_lag_cr_lo:.0f}–{olr_lag_cr_hi:.0f}% Lag crash</text>

  <rect x="{bar_x0}" y="268" width="{bar_w}" height="15" rx="3" fill="{sem['surface_muted']}" />
  <rect x="{bar_x0}" y="268" width="{intv_w(olr_intv)}" height="15" rx="3" fill="{sem['baseline_1']}" />
  <line x1="{bar_x0 + intv_w(20)}" y1="268" x2="{bar_x0 + intv_w(20)}" y2="283" stroke="#FFFFFF" stroke-width="1.2" />
  <line x1="{bar_x0 + intv_w(40)}" y1="268" x2="{bar_x0 + intv_w(40)}" y2="283" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{bar_x0 + bar_w + 8}" y="280.5" class="body-dark" fill="{sem['baseline_1']}">{olr_intv:.1f}%</text>
  <text x="760" y="302" class="body-dark" fill="{sem['warning_loss']}">High filter dependency</text>
  <text x="760" y="321" class="body-txt">Raw jumps to {olr_raw_viol:.1f}% ({olr_raw_crash:.0f}% crash)</text>

  <!-- ROW 4: DelayedVFA-v0 -->
  <g filter="url(#cardSh)">
    <rect x="18" y="342" width="984" height="80" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.1" />
    <rect x="18" y="342" width="6" height="80" rx="3" fill="{sem['accent_secondary']}" />
  </g>
  <rect x="32" y="358" width="34" height="46" rx="5" fill="{sem['accent_secondary_tint']}" />
  <circle cx="49" cy="381" r="10.5" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.9" />
  <polyline points="49,374 49,381 55,384" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.9" />

  <text x="74" y="366" class="row-title">4. Delayed / Partial Sensing</text>
  <text x="74" y="387" class="body-txt">DelayedVFA-v0 · 48–60 h lag</text>
  <text x="74" y="408" class="body-txt">Sparse assays delay VFA feedback</text>

  <rect x="316" y="356" width="100" height="25" rx="4" fill="{ctrl['SAC-Shield']['color']}" />
  <circle cx="326" cy="368.5" r="3.8" fill="#FFFFFF" />
  <text x="372" y="373.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC-Shield</text>

  <rect x="422" y="356" width="74" height="25" rx="4" fill="{ctrl['MPC']['color']}" />
  <polygon points="434,363 439,368.5 434,374 429,368.5" fill="#FFFFFF" />
  <text x="466" y="373.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">MPC</text>
  <text x="316" y="404" class="body-dark" fill="{sem['warning_loss']}">No realistic ctrl ≤ 2.0% OOD</text>

  <text x="522" y="366" class="body-dark">SAC-Shield: {del_sh_ood:.1f} k€ ({del_sh_viol:.1f}%)</text>
  <text x="522" y="387" class="body-dark">MPC: {del_mpc_ood:.1f} k€ ({del_mpc_viol:.1f}%, {del_mpc_crash:.0f}% crash)</text>
  <text x="522" y="408" class="body-txt" style="font-size:11.6px">PI {del_pi_ood:.1f} k€ · unshld FS/LSTM ≥{int(del_unshld_mem_min_crash)}% crash</text>

  <rect x="{bar_x0}" y="356" width="{bar_w}" height="15" rx="3" fill="{sem['surface_muted']}" />
  <rect x="{bar_x0}" y="356" width="{intv_w(del_intv)}" height="15" rx="3" fill="{sem['warning_loss']}" />
  <line x1="{bar_x0 + intv_w(20)}" y1="356" x2="{bar_x0 + intv_w(20)}" y2="371" stroke="#FFFFFF" stroke-width="1.2" />
  <line x1="{bar_x0 + intv_w(40)}" y1="356" x2="{bar_x0 + intv_w(40)}" y2="371" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{bar_x0 + bar_w + 8}" y="368.5" class="body-dark" fill="{sem['warning_loss']}">{del_intv:.1f}%</text>
  <text x="760" y="390" class="body-dark" fill="{sem['warning_loss']}">Peak filter dependency</text>
  <text x="760" y="409" class="body-txt">Raw jumps to {del_raw_viol:.1f}% ({del_raw_crash:.1f}% crash)</text>

  <!-- Common 0–60% scale axis -->
  <line x1="{bar_x0}" y1="430" x2="{bar_x0 + bar_w}" y2="430" stroke="{sem['ink_secondary']}" stroke-width="1.0" />
  <line x1="{bar_x0}" y1="427" x2="{bar_x0}" y2="433" stroke="{sem['ink_secondary']}" stroke-width="1.0" />
  <line x1="{bar_x0 + intv_w(20)}" y1="427" x2="{bar_x0 + intv_w(20)}" y2="433" stroke="{sem['ink_secondary']}" stroke-width="1.0" />
  <line x1="{bar_x0 + intv_w(40)}" y1="427" x2="{bar_x0 + intv_w(40)}" y2="433" stroke="{sem['ink_secondary']}" stroke-width="1.0" />
  <line x1="{bar_x0 + intv_w(60)}" y1="427" x2="{bar_x0 + intv_w(60)}" y2="433" stroke="{sem['ink_secondary']}" stroke-width="1.0" />
  <text x="{bar_x0}" y="447" text-anchor="middle" class="body-txt">0%</text>
  <text x="{bar_x0 + intv_w(20)}" y="447" text-anchor="middle" class="body-txt">20%</text>
  <text x="{bar_x0 + intv_w(40)}" y="447" text-anchor="middle" class="body-txt">40%</text>
  <text x="{bar_x0 + intv_w(60)}" y="447" text-anchor="middle" class="body-txt">60%</text>
  <text x="1002" y="447" text-anchor="end" class="body-txt">OOD Intv</text>

  <!-- PANEL b -->
  <text x="18" y="476" class="panel-tag">b</text>
  <text x="38" y="476" class="sec-title">Mandatory Safe-RL Attribution &amp; Statistical Reporting Contract (v0.2.0)</text>
  <line x1="18" y1="484" x2="1002" y2="484" stroke="{sem['primary_proposed']}" stroke-width="1.8" />

  <g filter="url(#cardSh)">
    <rect x="18" y="496" width="298" height="122" rx="7" fill="{sem['primary_proposed_tint']}" stroke="{sem['primary_proposed']}" stroke-width="1.3" />
  </g>
  <text x="32" y="520" class="row-title" fill="{sem['primary_proposed']}">1. Exact Safety &amp; Tail Risk</text>
  <text x="32" y="544" class="body-dark">Exact int ≤2%, ES₀₅/ES₉₅, Crash %</text>
  <text x="32" y="566" class="body-txt">Count post-crash steps as violated and</text>
  <text x="32" y="586" class="body-txt">use crossed-cluster bootstrap CIs.</text>
  <text x="32" y="607" class="body-dark" fill="{sem['primary_proposed']}">Goal: verify tail-risk protection</text>

  <line x1="318" y1="557" x2="352" y2="557" stroke="{sem['ink_primary']}" stroke-width="2.1" marker-end="url(#arrDark)" />

  <g filter="url(#cardSh)">
    <rect x="360" y="496" width="298" height="122" rx="7" fill="{sem['accent_amber_tint']}" stroke="#B4690E" stroke-width="1.3" />
  </g>
  <text x="374" y="520" class="row-title" fill="#7A4400">2. Shield Intervention Workload</text>
  <text x="374" y="544" class="body-dark">Log raw vs safe commands (Intv %)</text>
  <text x="374" y="566" class="body-txt">OOD-v1.5: {flex_intv:.1f}%–{codig_intv:.1f}% storage/co-dig</text>
  <text x="374" y="586" class="body-txt">vs {olr_intv:.1f}%–{del_intv:.1f}% shocks (+{d_olr_intv:.1f}–{d_del_intv:.1f} pp).</text>
  <text x="374" y="607" class="body-dark" fill="#7A4400">Goal: expose guardrail workload</text>

  <line x1="660" y1="557" x2="694" y2="557" stroke="{sem['ink_primary']}" stroke-width="2.1" marker-end="url(#arrDark)" />

  <g filter="url(#cardSh)">
    <rect x="702" y="496" width="300" height="122" rx="7" fill="{sem['warning_loss_tint']}" stroke="{sem['warning_loss']}" stroke-width="1.3" />
  </g>
  <text x="716" y="520" class="row-title" fill="{sem['warning_loss']}">3. Unshielded Raw Policy Ablation</text>
  <text x="716" y="544" class="body-dark">Evaluate trained policy without filter</text>
  <text x="716" y="566" class="body-txt">CoDig raw {codig_raw_viol:.1f}% ({codig_raw_crash:.0f}% crash) vs</text>
  <text x="716" y="586" class="body-txt">shock raw {olr_raw_viol:.1f}–{del_raw_viol:.1f}% ({olr_raw_crash:.0f}–{del_raw_crash:.0f}% crash).</text>
  <text x="716" y="607" class="body-dark" fill="{sem['warning_loss']}">Goal: prevent hidden confounds</text>

</svg>
</body>
</html>
"""

    res = render_html_to_print(
        html_content=html,
        stem="fig7_deployment_decision_map",
        width_mm=180.0,
        height_mm=112.24,
        dpi=450,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    build_fig7()
