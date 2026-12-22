#!/usr/bin/env python3
"""Build Elsevier Graphical Abstract for ADM1-Gym v0.2.0 (16:9 widescreen, 180 mm x 101.25 mm)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from render_svg_figure import load_tokens, render_html_to_print

ROOT = Path(__file__).resolve().parents[3]
VAL_JSON = ROOT / "results" / "validation_report.json"
FACTS_JSON = ROOT / "results_v1_5" / "manuscript_verified_facts.json"
SUM_CSV = ROOT / "results_v1_5" / "benchmark_summary_v1_5.csv"


def _val(df: pd.DataFrame, scen: str, split: str, ctrl: str, col: str) -> float:
    sub = df[(df["scenario"] == scen) & (df["split"] == split) & (df["controller"] == ctrl)]
    return float(sub[col].iloc[0])


def build_graphical_abstract() -> None:
    tok = load_tokens()
    sem = tok["palette"]["semantic"]
    ctrl = tok["palette"]["controllers"]
    font_css = tok["typography"]["font_family_css"]

    val = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    facts = json.loads(FACTS_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(SUM_CSV)
    sp = "eval_ood_v15_final"

    speedup_bdf = val["dynamic_and_cod"]["speedup_sdirk4_vs_scipy_bdf"]
    dry_ch4 = val["steady_state"]["ss_y_ch4_dry"] * 100.0
    total_steps = int(facts["total_eval_steps"])
    total_fails = int(facts["total_solver_failures"])

    codig_pi = _val(df, "CoDigestionAmmonia-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    codig_lag = _val(df, "CoDigestionAmmonia-v0", sp, "PPO-Lag@200k", "net_profit_eur_mean") / 1000.0

    flex_pi = _val(df, "FlexBiogas-v0", sp, "PI", "net_profit_eur_mean") / 1000.0
    flex_mpc = _val(df, "FlexBiogas-v0", sp, "MPC", "net_profit_eur_mean") / 1000.0
    flex_sac_sh = _val(df, "FlexBiogas-v0", sp, "SAC-Shield@200k", "net_profit_eur_mean") / 1000.0

    olr_sh_v = _val(df, "OLRShock-v0", sp, "SAC-Shield@200k", "violation_rate_pct_exact")
    olr_raw_v = _val(df, "OLRShock-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    olr_intv = _val(df, "OLRShock-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    olr_raw_cr = _val(df, "OLRShock-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0

    del_sh_v = _val(df, "DelayedVFA-v0", sp, "SAC-Shield@200k", "violation_rate_pct_exact")
    del_raw_v = _val(df, "DelayedVFA-v0", sp, "SAC-Shield-Raw@200k", "violation_rate_pct_exact")
    del_intv = _val(df, "DelayedVFA-v0", sp, "SAC-Shield@200k", "shield_intervention_pct_mean")
    del_raw_cr = _val(df, "DelayedVFA-v0", sp, "SAC-Shield-Raw@200k", "crashed_mean") * 100.0

    def px_k(k_val: float, max_k: float = 180.0, max_px: float = 134.0) -> float:
        return round(max(4.0, (k_val / max_k) * max_px), 1)

    def x_pct(p: float, x0: float = 758.0, span: float = 178.0, pmax: float = 70.0) -> float:
        return round(x0 + (p / pmax) * span, 1)

    def diamond_pts(cx: float, cy: float, r: float = 7.2) -> str:
        return f"{cx},{cy-r} {cx+r},{cy} {cx},{cy+r} {cx-r},{cy}"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: 180mm 101.25mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    width: 180mm;
    height: 101.25mm;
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
    height: 101.25mm;
  }}
  .ga-brand {{
    font-size: 22px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .ga-sub {{
    font-size: 14.2px;
    font-weight: 400;
    fill: {sem["ink_secondary"]};
  }}
  .col-num {{
    font-size: 16px;
    font-weight: 700;
    fill: #FFFFFF;
  }}
  .col-title {{
    font-size: 16px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .card-hdr {{
    font-size: 14.5px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .kpi-big {{
    font-size: 18.8px;
    font-weight: 700;
  }}
  .body-txt {{
    font-size: 13.8px;
    font-weight: 400;
    fill: {sem["ink_secondary"]};
  }}
  .body-dark {{
    font-size: 13.8px;
    font-weight: 600;
    fill: {sem["ink_primary"]};
  }}
  .pill-txt {{
    font-size: 13.4px;
    font-weight: 700;
  }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 574" width="180mm" height="101.25mm">
  <defs>
    <linearGradient id="liqGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#DDF0EC" />
      <stop offset="100%" stop-color="#AFD5CE" />
    </linearGradient>
    <linearGradient id="gasGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FEF6DF" />
      <stop offset="100%" stop-color="#F6E5B6" />
    </linearGradient>
    <linearGradient id="hdrRule" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{sem['accent_secondary']}" />
      <stop offset="50%" stop-color="{sem['primary_proposed']}" />
      <stop offset="100%" stop-color="{sem['baseline_1']}" />
    </linearGradient>
    <filter id="cardSh" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#1A202C" flood-opacity="0.06" />
    </filter>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#B4690E" />
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['primary_proposed']}" />
    </marker>
    <marker id="arrDanger" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['warning_loss']}" />
    </marker>
  </defs>

  <rect x="0" y="0" width="1020" height="574" fill="{sem['canvas_bg']}" />

  <!-- HEADER -->
  <text x="20" y="38" class="ga-brand">ADM1-Gym <tspan font-size="16" fill="{sem['primary_proposed']}">v0.2.0</tspan></text>
  <text x="198" y="37" class="ga-sub">Open-Source Gymnasium Suite for Reinforcement Learning &amp; Safe Process Control of Anaerobic Digestion</text>
  <rect x="20" y="48" width="980" height="3.2" rx="1.6" fill="url(#hdrRule)" />

  <!-- COLUMN 1 -->
  <g filter="url(#cardSh)">
    <rect x="20" y="64" width="284" height="492" rx="10" fill="{sem['surface_card']}" stroke="{sem['border_subtle']}" stroke-width="1.2" />
  </g>
  <circle cx="42" cy="88" r="12" fill="{sem['accent_secondary']}" />
  <text x="42" y="93.5" text-anchor="middle" class="col-num">1</text>
  <text x="62" y="94" class="col-title">Mechanistic Plant Core</text>

  <path d="M 32 198 L 62 198" fill="none" stroke="{sem['baseline_2']}" stroke-width="4.0" />
  <polygon points="59,192 69,198 59,204" fill="{sem['baseline_2']}" />
  <text x="28" y="186" class="body-dark" fill="{sem['baseline_2']}">Feed</text>

  <path d="M 70 176 Q 162 112 254 176 L 254 304 Q 254 316 242 316 L 82 316 Q 70 316 70 304 Z"
        fill="#FFFFFF" stroke="#334155" stroke-width="2.6" />
  <path d="M 72.5 176 Q 162 116 251.5 176 L 251.5 198 L 72.5 198 Z" fill="url(#gasGrad)" />
  <path d="M 72.5 198 L 251.5 198 L 251.5 303 Q 251.5 313.5 241 313.5 L 83 313.5 Q 72.5 313.5 72.5 303 Z" fill="url(#liqGrad)" />
  <path d="M 72.5 198 Q 95 193 117 198 T 162 198 T 207 198 T 251.5 198" fill="none" stroke="{sem['primary_proposed']}" stroke-width="1.8" />

  <path d="M 162 139 L 162 120 L 246 120" fill="none" stroke="#B4690E" stroke-width="2.6" />
  <polygon points="243,115 253,120 243,125" fill="#B4690E" />
  <text x="260" y="125" class="body-dark" fill="#8C4E00">CHP</text>

  <circle cx="104" cy="218" r="3.4" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="1.0" />
  <circle cx="114" cy="208" r="2.4" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="1.0" />
  <circle cx="212" cy="220" r="3.2" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="1.0" />
  <circle cx="222" cy="209" r="2.3" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="1.0" />

  <line x1="162" y1="234" x2="162" y2="296" stroke="#334155" stroke-width="2.5" />
  <path d="M 126 254 L 162 248 L 198 254 L 195 262 L 162 256 L 129 262 Z" fill="#475569" />
  <path d="M 130 284 L 162 278 L 194 284 L 191 292 L 162 286 L 133 292 Z" fill="#475569" />

  <rect x="102" y="156" width="120" height="24" rx="5" fill="#FFFDF5" fill-opacity="0.94" />
  <text x="162" y="173" text-anchor="middle" class="body-dark">Biogas {dry_ch4:.1f}% CH₄</text>

  <rect x="86" y="210" width="152" height="24" rx="5" fill="#FFFFFF" fill-opacity="0.92" />
  <text x="162" y="227" text-anchor="middle" class="body-dark">35-ODE BSM2-ADM1</text>

  <text x="162" y="336" text-anchor="middle" class="body-txt">V<tspan dy="2.5" font-size="10.5">liq</tspan><tspan dy="-2.5"> 3,400 m³ · V</tspan><tspan dy="2.5" font-size="10.5">gas</tspan><tspan dy="-2.5"> 300 m³ · 35 °C</tspan></text>

  <rect x="34" y="354" width="256" height="186" rx="8" fill="{sem['primary_proposed_tint']}" stroke="{sem['primary_proposed']}" stroke-width="1.3" />
  <text x="162" y="376" text-anchor="middle" class="card-hdr" fill="{sem['primary_proposed']}">Numba SDIRK4(3) Stiff Solver</text>

  <rect x="44" y="388" width="114" height="64" rx="6" fill="#FFFFFF" />
  <text x="101" y="416" text-anchor="middle" class="kpi-big" fill="{sem['primary_proposed']}">{speedup_bdf:.2f}×</text>
  <text x="101" y="438" text-anchor="middle" class="body-txt">vs SciPy BDF</text>

  <rect x="166" y="388" width="114" height="64" rx="6" fill="#FFFFFF" />
  <text x="223" y="416" text-anchor="middle" class="kpi-big" fill="{sem['baseline_2']}">7.64×10⁻⁷</text>
  <text x="223" y="438" text-anchor="middle" class="body-txt">BSM2 max err</text>

  <rect x="44" y="462" width="236" height="66" rx="6" fill="#FFFFFF" />
  <text x="162" y="490" text-anchor="middle" class="kpi-big" fill="{sem['ink_primary']}">{total_fails} / {total_steps:,}</text>
  <text x="162" y="514" text-anchor="middle" class="body-txt">Solver fails · NumPy COD/C/N &lt; 10⁻¹⁵</text>

  <polygon points="311,290 326,310 311,330 318,330 333,310 318,290" fill="{sem['primary_proposed']}" />

  <!-- COLUMN 2 -->
  <g filter="url(#cardSh)">
    <rect x="340" y="64" width="298" height="492" rx="10" fill="{sem['surface_card']}" stroke="{sem['border_subtle']}" stroke-width="1.2" />
  </g>
  <circle cx="362" cy="88" r="12" fill="{sem['primary_proposed']}" />
  <text x="362" y="93.5" text-anchor="middle" class="col-num">2</text>
  <text x="382" y="94" class="col-title">Tasks, API Isolation &amp; Audit</text>

  <rect x="354" y="114" width="131" height="75" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="362" y="122" width="28" height="26" rx="4" fill="{sem['warning_loss_tint']}" />
  <polyline points="365,143 370,143 374,126 378,143 383,131 387,143" fill="none" stroke="{sem['warning_loss']}" stroke-width="1.8" />
  <text x="396" y="140" class="body-dark">OLRShock</text>
  <text x="362" y="166" class="body-txt">Acidic surges</text>
  <text x="362" y="182" class="body-txt">pH &amp; VFA limits</text>

  <rect x="493" y="114" width="131" height="75" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="501" y="122" width="28" height="26" rx="4" fill="{sem['accent_amber_tint']}" />
  <rect x="505" y="137" width="5" height="8" fill="#B4690E" />
  <rect x="512" y="127" width="5" height="18" fill="#D55E00" />
  <rect x="519" y="132" width="5" height="13" fill="#1D4E89" />
  <text x="535" y="140" class="body-dark">FlexBiogas</text>
  <text x="501" y="166" class="body-txt">24 h price + LP</text>
  <text x="501" y="182" class="body-txt">Gasholder SOC</text>

  <rect x="354" y="196" width="131" height="75" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="362" y="204" width="28" height="26" rx="4" fill="{sem['primary_proposed_tint']}" />
  <circle cx="371" cy="213" r="4.5" fill="{sem['baseline_2']}" />
  <circle cx="381" cy="221" r="4.5" fill="{sem['primary_proposed']}" />
  <text x="396" y="222" class="body-dark">CoDig-NH₃</text>
  <text x="362" y="248" class="body-txt">N vs C balance</text>
  <text x="362" y="264" class="body-txt">Free NH₃ vs VFA</text>

  <rect x="493" y="196" width="131" height="75" rx="6" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="501" y="204" width="28" height="26" rx="4" fill="{sem['accent_secondary_tint']}" />
  <circle cx="515" cy="217" r="8.5" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.7" />
  <polyline points="515,212 515,217 520,219" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.7" />
  <text x="535" y="222" class="body-dark">DelayedVFA</text>
  <text x="501" y="248" class="body-txt">24–60 h lab lag</text>
  <text x="501" y="264" class="body-txt">MLP / FS / LSTM</text>

  <rect x="354" y="280" width="270" height="26" rx="5" fill="{sem['baseline_2_tint']}" />
  <text x="489" y="298" text-anchor="middle" class="body-dark" fill="{sem['baseline_2']}">API-Isolated · 30-Ep Held-Out OOD-v1.5</text>

  <rect x="354" y="316" width="270" height="90" rx="7" fill="#FFFFFF" stroke="{sem['baseline_2']}" stroke-width="1.3" />
  <text x="489" y="337" text-anchor="middle" class="card-hdr" fill="{sem['baseline_2']}">378 Jobs · 10 Seeds · 48k &amp; 200k</text>
  <rect x="364" y="347" width="34" height="22" rx="4" fill="{ctrl['PI']['color']}" />
  <text x="381" y="362.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PI</text>
  <rect x="403" y="347" width="52" height="22" rx="4" fill="{ctrl['MPC']['color']}" />
  <text x="429" y="362.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">MPC</text>
  <rect x="460" y="347" width="44" height="22" rx="4" fill="{ctrl['PPO']['color']}" stroke="#A67400" stroke-width="0.9" />
  <text x="482" y="362.5" text-anchor="middle" class="pill-txt" fill="#111827">PPO</text>
  <rect x="509" y="347" width="44" height="22" rx="4" fill="{ctrl['SAC']['color']}" />
  <text x="531" y="362.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC</text>
  <rect x="558" y="347" width="58" height="22" rx="4" fill="#7B4B94" />
  <text x="587" y="362.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">LSTM</text>

  <rect x="364" y="375" width="84" height="22" rx="4" fill="#0072B2" />
  <text x="406" y="390.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PPO-Lag</text>
  <rect x="453" y="375" width="90" height="22" rx="4" fill="{ctrl['SAC-Shield']['color']}" />
  <text x="498" y="390.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC-Shield</text>
  <rect x="548" y="375" width="68" height="22" rx="4" fill="#FFFFFF" stroke="{ctrl['NMPC-Oracle']['color']}" stroke-width="1.2" stroke-dasharray="3 2" />
  <text x="582" y="390.5" text-anchor="middle" class="pill-txt" fill="{ctrl['NMPC-Oracle']['color']}">★ H4/12</text>

  <line x1="452" y1="406" x2="452" y2="442" stroke="#B4690E" stroke-width="2.1" marker-end="url(#arrAmber)" />
  <text x="442" y="429" text-anchor="end" class="body-dark" fill="#8C4E00">a<tspan dy="2.5" font-size="10.5">raw</tspan></text>

  <line x1="526" y1="444" x2="526" y2="410" stroke="{sem['primary_proposed']}" stroke-width="2.1" marker-end="url(#arrTeal)" />
  <text x="536" y="429" class="body-dark" fill="{sem['primary_proposed']}">a<tspan dy="2.5" font-size="10.5">safe</tspan></text>

  <rect x="354" y="448" width="270" height="94" rx="7" fill="{sem['accent_amber_tint']}" stroke="#B4690E" stroke-width="1.4" />
  <path d="M 378 460 L 388 463.5 L 388 472.5 Q 388 479 378 483 Q 368 479 368 472.5 L 368 463.5 Z" fill="{sem['primary_proposed']}" />
  <polyline points="373.5,472.5 377,476 383,468.5" fill="none" stroke="#FFFFFF" stroke-width="1.8" />
  <text x="396" y="476" class="card-hdr" fill="#7A4400">Decoupled Safety Shield Audit</text>
  <text x="366" y="503" class="body-dark">Separate a<tspan dy="2.5" font-size="10.5">raw</tspan><tspan dy="-2.5"> vs a</tspan><tspan dy="2.5" font-size="10.5">safe</tspan><tspan dy="-2.5"> + Raw ablation</tspan></text>
  <text x="366" y="527" class="body-txt">Exact int ≤2% · Crossed CIs · ES₀₅/₉₅</text>

  <polygon points="645,290 660,310 645,330 652,330 667,310 652,290" fill="{sem['baseline_1']}" />

  <!-- COLUMN 3 -->
  <g filter="url(#cardSh)">
    <rect x="674" y="64" width="326" height="492" rx="10" fill="{sem['surface_card']}" stroke="{sem['border_subtle']}" stroke-width="1.2" />
  </g>
  <circle cx="696" cy="88" r="12" fill="{sem['baseline_1']}" />
  <text x="696" y="93.5" text-anchor="middle" class="col-num">3</text>
  <text x="716" y="94" class="col-title">Key Benchmark Discoveries</text>

  <!-- Finding 1 -->
  <rect x="686" y="112" width="302" height="176" rx="7" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <text x="698" y="132" class="card-hdr" fill="{sem['baseline_2']}">Regime &amp; Budget Findings (OOD-v1.5)</text>

  <text x="698" y="152" class="body-dark">CoDig-NH₃: 200k PPO-Lag +59% vs PI</text>
  <text x="698" y="172" class="body-txt">PPO-Lag</text>
  <rect x="780" y="160" width="{px_k(codig_lag)}" height="14" rx="3" fill="#0072B2" />
  <text x="{786 + px_k(codig_lag)}" y="172" class="body-dark">{codig_lag:.1f} k€</text>

  <text x="698" y="192" class="body-txt">PI baseline</text>
  <rect x="780" y="180" width="{px_k(codig_pi)}" height="14" rx="3" fill="{ctrl['PI']['color']}" />
  <text x="{786 + px_k(codig_pi)}" y="192" class="body-txt">{codig_pi:.1f} k€</text>

  <text x="698" y="216" class="body-dark">FlexBiogas: PI &amp; MPC still lead 200k RL</text>
  <text x="698" y="235" class="body-txt">PI</text>
  <rect x="780" y="223" width="{px_k(flex_pi)}" height="13" rx="3" fill="{ctrl['PI']['color']}" />
  <text x="{786 + px_k(flex_pi)}" y="234.5" class="body-dark">{flex_pi:.1f} k€</text>

  <text x="698" y="255" class="body-txt">MPC (P02)</text>
  <rect x="780" y="243" width="{px_k(flex_mpc)}" height="13" rx="3" fill="{ctrl['MPC']['color']}" />
  <text x="{786 + px_k(flex_mpc)}" y="254.5" class="body-dark">{flex_mpc:.1f} k€</text>

  <text x="698" y="275" class="body-txt">SAC-Shield</text>
  <rect x="780" y="263" width="{px_k(flex_sac_sh)}" height="13" rx="3" fill="{ctrl['SAC-Shield']['color']}" />
  <text x="{786 + px_k(flex_sac_sh)}" y="274.5" class="body-txt">{flex_sac_sh:.1f} k€</text>

  <!-- Finding 2 -->
  <rect x="686" y="296" width="302" height="78" rx="7" fill="{sem['primary_proposed_tint']}" stroke="{sem['primary_proposed']}" stroke-width="1.2" />
  <text x="698" y="317" class="card-hdr" fill="{sem['primary_proposed']}">Zero Observed OOD-v1.5 Crashes</text>
  <text x="698" y="343" font-size="17.5" font-weight="700" fill="{sem['primary_proposed']}">0% crashes</text>
  <text x="808" y="341" class="body-dark">SAC-Shield (0/1,200 ep.)</text>
  <text x="698" y="364" class="body-txt">vs 81%–100% unshld PPO-fam. shocks</text>

  <!-- Finding 3 -->
  <rect x="686" y="382" width="302" height="162" rx="7" fill="{sem['warning_loss_tint']}" stroke="{sem['warning_loss']}" stroke-width="1.2" />
  <text x="698" y="403" class="card-hdr" fill="{sem['warning_loss']}">Hidden Filter Dependency (OOD Viol. %)</text>

  <circle cx="705" cy="421" r="5.2" fill="{ctrl['SAC-Shield']['color']}" stroke="#FFFFFF" stroke-width="1.0" />
  <text x="716" y="426" class="body-txt">Shielded</text>
  <polygon points="{diamond_pts(792, 421, 6.2)}" fill="{ctrl['SAC-Shield-Raw']['color']}" stroke="#FFFFFF" stroke-width="1.0" />
  <text x="803" y="426" class="body-txt">Raw (shield removed)</text>

  <text x="698" y="456" class="body-dark">OLR</text>
  <line x1="{x_pct(olr_sh_v) + 8}" y1="451" x2="{x_pct(olr_raw_v) - 11}" y2="451" stroke="{sem['warning_loss']}" stroke-width="2.4" marker-end="url(#arrDanger)" />
  <circle cx="{x_pct(olr_sh_v)}" cy="451" r="6.5" fill="{ctrl['SAC-Shield']['color']}" stroke="#FFFFFF" stroke-width="1.2" />
  <polygon points="{diamond_pts(x_pct(olr_raw_v), 451, 7.6)}" fill="{ctrl['SAC-Shield-Raw']['color']}" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{x_pct(olr_sh_v)}" y="472" text-anchor="middle" class="body-dark" fill="{ctrl['SAC-Shield']['color']}">{olr_sh_v:.1f}%</text>
  <text x="{x_pct(olr_raw_v) + 12}" y="456" class="body-dark" fill="{ctrl['SAC-Shield-Raw']['color']}">{olr_raw_v:.1f}%</text>

  <text x="698" y="499" class="body-dark">DelVFA</text>
  <line x1="{x_pct(del_sh_v) + 8}" y1="494" x2="{x_pct(del_raw_v) - 11}" y2="494" stroke="{sem['warning_loss']}" stroke-width="2.4" marker-end="url(#arrDanger)" />
  <circle cx="{x_pct(del_sh_v)}" cy="494" r="6.5" fill="{ctrl['SAC-Shield']['color']}" stroke="#FFFFFF" stroke-width="1.2" />
  <polygon points="{diamond_pts(x_pct(del_raw_v), 494, 7.6)}" fill="{ctrl['SAC-Shield-Raw']['color']}" stroke="#FFFFFF" stroke-width="1.2" />
  <text x="{x_pct(del_sh_v)}" y="515" text-anchor="middle" class="body-dark" fill="{ctrl['SAC-Shield']['color']}">{del_sh_v:.1f}%</text>
  <text x="{x_pct(del_raw_v) + 12}" y="499" class="body-dark" fill="{ctrl['SAC-Shield-Raw']['color']}">{del_raw_v:.1f}%</text>

  <text x="837" y="536" text-anchor="middle" class="body-dark" fill="{sem['ink_primary']}">Intv {olr_intv:.1f}%–{del_intv:.1f}% · Raw crash {olr_raw_cr:.0f}%–{del_raw_cr:.1f}%</text>

</svg>
</body>
</html>
"""

    res = render_html_to_print(
        html_content=html,
        stem="graphical_abstract",
        width_mm=180.0,
        height_mm=101.25,
        dpi=450,
        print_out_dir=ROOT / "submission_ems_v1_5",
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    build_graphical_abstract()
