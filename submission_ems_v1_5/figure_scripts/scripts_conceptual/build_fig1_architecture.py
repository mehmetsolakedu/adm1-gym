#!/usr/bin/env python3
"""Build Fig. 1 (ADM1-Gym v0.2.0 cyber-physical architecture) using Headless Chrome + PyMuPDF.

SVG coordinate contract: viewBox 1020 x 652 at standalone 180 mm x 115.06 mm -> 2.0 SVG units = 1.0 pt.
Principal text sizes >= 14 SVG units (>= 7.0 pt at standalone 180 mm artwork scale); chemical/variable subscripts use 10.5 SVG units (5.25 pt).
"""

from __future__ import annotations

import json
from pathlib import Path

from render_svg_figure import load_tokens, render_html_to_print

ROOT = Path(__file__).resolve().parents[3]
VAL_JSON = ROOT / "results" / "validation_report.json"
FACTS_JSON = ROOT / "results_v1_5" / "manuscript_verified_facts.json"


def build_fig1() -> None:
    tok = load_tokens()
    sem = tok["palette"]["semantic"]
    ctrl = tok["palette"]["controllers"]
    spl = tok["palette"]["splits"]

    val = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    facts = json.loads(FACTS_JSON.read_text(encoding="utf-8"))

    speedup_bdf = val["dynamic_and_cod"]["speedup_sdirk4_vs_scipy_bdf"]  # 8.9128
    dry_ch4_pct = val["steady_state"]["ss_y_ch4_dry"] * 100.0            # 64.22
    total_steps = int(facts["total_eval_steps"])                          # 6333672
    total_fails = int(facts["total_solver_failures"])                     # 0

    font_css = tok["typography"]["font_family_css"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: 180mm 115.06mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    width: 180mm;
    height: 115.06mm;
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
    height: 115.06mm;
  }}
  .panel-tag {{
    font-size: 21px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .zone-title {{
    font-size: 16.5px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .card-title {{
    font-size: 15px;
    font-weight: 700;
    fill: {sem["ink_primary"]};
  }}
  .body-txt {{
    font-size: 14px;
    font-weight: 400;
    fill: {sem["ink_secondary"]};
  }}
  .body-dark {{
    font-size: 14px;
    font-weight: 600;
    fill: {sem["ink_primary"]};
  }}
  .pill-txt {{
    font-size: 14px;
    font-weight: 700;
  }}
  .arrow-lbl {{
    font-size: 14px;
    font-weight: 600;
  }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 652" width="180mm" height="115.06mm">
  <defs>
    <linearGradient id="liqGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#DDF0EC" />
      <stop offset="55%" stop-color="#C6E4DE" />
      <stop offset="100%" stop-color="#AFD5CE" />
    </linearGradient>
    <linearGradient id="gasGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FEF6DF" />
      <stop offset="100%" stop-color="#F6E5B8" />
    </linearGradient>
    <linearGradient id="shieldBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#E6F4F0" />
      <stop offset="100%" stop-color="#FEF7E3" />
    </linearGradient>
    <filter id="softShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#1A202C" flood-opacity="0.06" />
    </filter>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['ink_primary']}" />
    </marker>
    <marker id="arrMuted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['ink_secondary']}" />
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['primary_proposed']}" />
    </marker>
    <marker id="arrNavy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['baseline_2']}" />
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#B4690E" />
    </marker>
    <marker id="arrTerra" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{sem['baseline_1']}" />
    </marker>
  </defs>

  <rect x="0" y="0" width="1020" height="652" fill="{sem['canvas_bg']}" />

  <!-- TOP ZONE HEADERS -->
  <text x="16" y="33" class="panel-tag">a</text>
  <text x="36" y="33" class="zone-title">Mechanistic Plant &amp; Stiff Core</text>
  <line x1="16" y1="41" x2="314" y2="41" stroke="{sem['accent_secondary']}" stroke-width="2.0" />

  <text x="358" y="33" class="panel-tag">b</text>
  <text x="378" y="33" class="zone-title">Gymnasium Tasks &amp; API Isolation</text>
  <line x1="358" y1="41" x2="662" y2="41" stroke="{sem['primary_proposed']}" stroke-width="2.0" />

  <text x="716" y="33" class="panel-tag">c</text>
  <text x="736" y="33" class="zone-title">Controllers &amp; Telemetry (v0.2.0)</text>
  <line x1="716" y1="41" x2="1004" y2="41" stroke="{sem['baseline_2']}" stroke-width="2.0" />

  <!-- ZONE a: SeedSequence SplitSpec + 35-ODE Digester + Numba SDIRK4(3) -->
  <g filter="url(#softShadow)">
    <rect x="16" y="52" width="298" height="88" rx="8" fill="{sem['baseline_2_tint']}" stroke="{sem['baseline_2']}" stroke-width="1.3" />
  </g>
  <text x="28" y="72" class="card-title" fill="{sem['baseline_2']}">SplitSpec SeedSequence Registry</text>

  <rect x="28" y="81" width="54" height="22" rx="4" fill="{spl['train']}" />
  <text x="55" y="96.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">train</text>

  <rect x="88" y="81" width="90" height="22" rx="4" fill="{spl['eval_id']}" />
  <text x="133" y="96.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">eval_id (10)</text>

  <rect x="184" y="81" width="118" height="22" rx="4" fill="{spl['eval_ood']}" />
  <text x="243" y="96.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">OOD-v1.5 (30)</text>

  <polyline points="28,128 42,127 51,120 60,128 71,127 80,117 89,128 97,126" fill="none" stroke="{spl['eval_id']}" stroke-width="1.8" />
  <polyline points="97,126 104,112 111,126 118,110 125,126" fill="none" stroke="{spl['eval_ood']}" stroke-width="2.0" />
  <text x="302" y="129" text-anchor="end" class="body-txt">+ eval_ood (10) · Shocks</text>

  <line x1="165" y1="140" x2="165" y2="158" stroke="{sem['baseline_2']}" stroke-width="2.0" marker-end="url(#arrNavy)" />

  <!-- a2: 35-ODE BSM2-ADM1 Anaerobic Digester -->
  <g filter="url(#softShadow)">
    <rect x="16" y="162" width="298" height="216" rx="8" fill="{sem['surface_card']}" stroke="{sem['accent_secondary']}" stroke-width="1.4" />
  </g>
  <text x="28" y="182" class="card-title" fill="{sem['accent_secondary']}">BSM2-ADM1 Reactor (35 ODEs)</text>
  <text x="28" y="201" class="body-txt">Mesophilic 35 °C · Nom. HRT 20 d · 170 m³/d</text>

  <path d="M 28 258 Q 85 208 142 258 L 142 356 Q 142 364 134 364 L 36 364 Q 28 364 28 356 Z"
        fill="#FFFFFF" stroke="#4A5568" stroke-width="2.1" />
  <path d="M 30 258 Q 85 211 140 258 L 140 280 L 30 280 Z" fill="url(#gasGrad)" />
  <path d="M 30 280 L 140 280 L 140 355 Q 140 362 133 362 L 37 362 Q 30 362 30 355 Z" fill="url(#liqGrad)" />
  <path d="M 30 280 Q 48 276 66 280 T 102 280 T 140 280" fill="none" stroke="{sem['primary_proposed']}" stroke-width="1.5" />
  <path d="M 85 232 L 85 215 L 135 215" fill="none" stroke="#B4690E" stroke-width="2.0" marker-end="url(#arrAmber)" />
  <circle cx="48" cy="292" r="2.4" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="0.9" />
  <circle cx="55" cy="285" r="1.8" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="0.9" />
  <circle cx="118" cy="293" r="2.4" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="0.9" />
  <circle cx="124" cy="285" r="1.8" fill="#FFFFFF" stroke="{sem['primary_proposed']}" stroke-width="0.9" />

  <rect x="38" y="237" width="94" height="38" rx="4" fill="#FFFDF5" fill-opacity="0.90" />
  <text x="85" y="253" text-anchor="middle" class="body-dark">CH₄ {dry_ch4_pct:.1f}%</text>
  <text x="85" y="270" text-anchor="middle" class="body-txt">V<tspan dy="2.5" font-size="10.5">gas</tspan><tspan dy="-2.5"> 300 m³</tspan></text>

  <line x1="85" y1="312" x2="85" y2="354" stroke="#334155" stroke-width="2.0" />
  <path d="M 65 326 L 85 322 L 105 326 L 103 332 L 85 328 L 67 332 Z" fill="#475569" />
  <path d="M 67 348 L 85 344 L 103 348 L 101 354 L 85 350 L 69 354 Z" fill="#475569" />

  <rect x="36" y="290" width="98" height="22" rx="4" fill="#FFFFFF" fill-opacity="0.90" />
  <text x="85" y="305.5" text-anchor="middle" class="body-dark">V<tspan dy="2.5" font-size="10.5">liq</tspan><tspan dy="-2.5"> 3,400 m³</tspan></text>

  <rect x="152" y="213" width="152" height="98" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <text x="160" y="231" class="body-dark" fill="{sem['accent_secondary']}">4-Step AD Cascade</text>
  <text x="160" y="249" class="body-txt">1. Hydrolysis</text>
  <text x="160" y="267" class="body-txt">2. Acidogenesis (VFA)</text>
  <text x="160" y="285" class="body-txt">3. Acetogenesis (H₂)</text>
  <text x="160" y="303" class="body-txt">4. Methanogenesis</text>

  <rect x="152" y="317" width="152" height="48" rx="5" fill="{sem['accent_secondary_tint']}" stroke="{sem['accent_secondary']}" stroke-width="0.9" />
  <text x="228" y="336" text-anchor="middle" class="body-dark">Exact S<tspan dy="2.5" font-size="10.5">H+</tspan><tspan dy="-2.5"> → pH</tspan></text>
  <text x="228" y="356" text-anchor="middle" class="body-txt">Free NH₃ &amp; Hill inhib.</text>

  <line x1="145" y1="378" x2="145" y2="395" stroke="{sem['accent_secondary']}" stroke-width="1.8" marker-end="url(#arrDark)" />
  <line x1="185" y1="397" x2="185" y2="380" stroke="{sem['primary_proposed']}" stroke-width="1.8" marker-end="url(#arrTeal)" />

  <!-- a3: Numba SDIRK4(3) Stiff Integrator -->
  <g filter="url(#softShadow)">
    <rect x="16" y="400" width="298" height="96" rx="8" fill="{sem['primary_proposed_tint']}" stroke="{sem['primary_proposed']}" stroke-width="1.4" />
  </g>
  <text x="28" y="421" class="card-title" fill="{sem['primary_proposed']}">Numba SDIRK4(3) Stiff Engine</text>
  <text x="28" y="442" class="body-dark">{speedup_bdf:.2f}× SciPy BDF · err 7.64×10⁻⁷</text>
  <text x="28" y="462" class="body-txt">NumPy-RHS COD/C/N &lt; 10⁻¹⁵ · SHA-256</text>
  <text x="28" y="483" class="body-dark" fill="{sem['primary_proposed']}">Faults: {total_fails} / {total_steps:,} steps</text>

  <!-- ZONE b: 4 GYMNASIUM TASKS + STRICT API ISOLATION + SHIELD -->
  <g filter="url(#softShadow)">
    <rect x="358" y="52" width="304" height="326" rx="8" fill="{sem['surface_card']}" stroke="{sem['primary_proposed']}" stroke-width="1.4" />
  </g>
  <text x="369" y="72" class="card-title" fill="{sem['primary_proposed']}">4 Gymnasium Tasks (60 d · 240 steps)</text>

  <rect x="366" y="82" width="288" height="59" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="372" y="92" width="30" height="39" rx="4" fill="{sem['warning_loss_tint']}" />
  <polyline points="375,122 380,122 385,100 390,122 395,106 399,122" fill="none" stroke="{sem['warning_loss']}" stroke-width="2.0" />
  <text x="408" y="104" class="body-dark">1. OLRShock-v0 <tspan class="body-txt" font-weight="400">(9D online)</tspan></text>
  <text x="408" y="126" class="body-txt">pH 6.6–8.0 · VFA ≤ 1.5 kg COD/m³</text>

  <rect x="366" y="147" width="288" height="59" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="372" y="157" width="30" height="39" rx="4" fill="{sem['accent_amber_tint']}" />
  <rect x="376" y="180" width="5.2" height="11" fill="#B4690E" />
  <rect x="384" y="166" width="5.2" height="25" fill="#D55E00" />
  <rect x="392" y="173" width="5.2" height="18" fill="#1D4E89" />
  <text x="408" y="169" class="body-dark">2. FlexBiogas-v0 <tspan class="body-txt" font-weight="400">(12D · 24 h price)</tspan></text>
  <text x="408" y="191" class="body-txt">CHP dispatch · SOC 0.10–0.90 + LP</text>

  <rect x="366" y="212" width="288" height="59" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="372" y="222" width="30" height="39" rx="4" fill="{sem['primary_proposed_tint']}" />
  <circle cx="381" cy="235" r="5.0" fill="{sem['baseline_2']}" />
  <circle cx="393" cy="247" r="5.0" fill="{sem['primary_proposed']}" />
  <line x1="385" y1="239" x2="389" y2="243" stroke="{sem['ink_primary']}" stroke-width="1.5" />
  <text x="408" y="234" class="body-dark">3. CoDigestionAmmonia-v0 <tspan class="body-txt" font-weight="400">(10D)</tspan></text>
  <text x="408" y="256" class="body-txt">N vs C ratio · NH₃ ≤ 91 mg N/L</text>

  <rect x="366" y="277" width="288" height="59" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <rect x="372" y="287" width="30" height="39" rx="4" fill="{sem['accent_secondary_tint']}" />
  <circle cx="387" cy="306" r="9.5" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.8" />
  <polyline points="387,299.5 387,306 392.5,309" fill="none" stroke="{sem['accent_secondary']}" stroke-width="1.8" />
  <text x="408" y="299" class="body-dark">4. DelayedVFA-v0 <tspan class="body-txt" font-weight="400">(10D partial)</tspan></text>
  <text x="408" y="321" class="body-txt">24–60 h lab VFA · + FrameStack/LSTM</text>

  <rect x="366" y="344" width="288" height="24" rx="4" fill="{sem['primary_proposed_tint']}" stroke="{sem['primary_proposed']}" stroke-width="0.8" />
  <text x="510" y="361" text-anchor="middle" class="body-dark" fill="{sem['primary_proposed']}">StrictObsOnlyWrapper + PlantPublicSpec</text>

  <!-- b2: Decoupled SafetyShieldWrapper -->
  <g filter="url(#softShadow)">
    <rect x="358" y="400" width="304" height="96" rx="8" fill="url(#shieldBg)" stroke="#B4690E" stroke-width="1.5" />
  </g>
  <path d="M 379 410 L 389 413.5 L 389 422.5 Q 389 429.5 379 433.5 Q 369 429.5 369 422.5 L 369 413.5 Z"
        fill="{sem['primary_proposed']}" stroke="#FFFFFF" stroke-width="0.9" />
  <polyline points="374.5,422.5 378,426 384,418.5" fill="none" stroke="#FFFFFF" stroke-width="1.8" />
  <text x="397" y="426" class="card-title" fill="#7A4400">SafetyShieldWrapper (Optional)</text>
  <text x="369" y="453" class="body-txt">Obs-only piecewise envelope projection</text>
  <text x="369" y="476" class="body-dark">Logs a<tspan dy="2.5" font-size="10.5">raw</tspan><tspan dy="-2.5"> vs a</tspan><tspan dy="2.5" font-size="10.5">safe</tspan><tspan dy="-2.5"> · Raw ablation</tspan></text>

  <line x1="510" y1="400" x2="510" y2="382" stroke="{sem['primary_proposed']}" stroke-width="2.1" marker-end="url(#arrTeal)" />
  <text x="520" y="394" class="arrow-lbl" fill="{sem['primary_proposed']}">a<tspan dy="2.5" font-size="10.5">safe</tspan></text>

  <!-- ZONE c: MATCHED CONTROLLERS + EVALUATION TELEMETRY -->
  <g filter="url(#softShadow)">
    <rect x="716" y="52" width="288" height="326" rx="8" fill="{sem['surface_card']}" stroke="{sem['baseline_2']}" stroke-width="1.4" />
  </g>
  <text x="728" y="72" class="card-title" fill="{sem['baseline_2']}">API-Isolated Obs-Only Controllers</text>

  <text x="728" y="96" class="body-dark">Classical &amp; Surrogate</text>
  <rect x="728" y="104" width="64" height="25" rx="4" fill="{ctrl['PI']['color']}" />
  <rect x="737" y="112.5" width="8" height="8" fill="#FFFFFF" />
  <text x="768" y="121.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">PI</text>

  <rect x="798" y="104" width="194" height="25" rx="4" fill="{ctrl['MPC']['color']}" />
  <polygon points="813,111 818.5,116.5 813,122 807.5,116.5" fill="#FFFFFF" />
  <text x="903" y="121.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">MPC (P02 yield, H = 6)</text>

  <text x="728" y="153" class="body-dark">Unconstrained &amp; Recurrent RL</text>
  <rect x="728" y="161" width="76" height="25" rx="4" fill="{ctrl['PPO']['color']}" stroke="#A67400" stroke-width="1.0" />
  <polygon points="736,170 745,170 740.5,178" fill="#111827" />
  <text x="774" y="178.5" text-anchor="middle" class="pill-txt" fill="#111827">PPO</text>

  <rect x="810" y="161" width="76" height="25" rx="4" fill="{ctrl['SAC']['color']}" />
  <polygon points="822,169 827,177 817,177" fill="#FFFFFF" />
  <text x="856" y="178.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC</text>

  <rect x="892" y="161" width="100" height="25" rx="4" fill="#7B4B94" />
  <polygon points="904,169 909,173.5 904,178 899,173.5" fill="#FFFFFF" />
  <text x="950" y="178.5" text-anchor="middle" class="pill-txt" fill="#FFFFFF">RecPPO</text>

  <text x="728" y="210" class="body-dark">Safe-RL &amp; Memory Ablations</text>
  <rect x="728" y="218" width="264" height="28" rx="4" fill="{ctrl['PPO-Lag']['color']}" stroke="#2779B0" stroke-width="1.0" />
  <path d="M 744 227 H 748 V 231 H 752 V 235 H 748 V 239 H 744 V 235 H 740 V 231 H 744 Z" fill="#111827" />
  <text x="868" y="237" text-anchor="middle" class="pill-txt" fill="#111827">PPO-Lag (+FS11/20) · FixCost</text>

  <rect x="728" y="254" width="264" height="28" rx="4" fill="{ctrl['SAC-Shield']['color']}" />
  <circle cx="746" cy="268" r="5" fill="#FFFFFF" />
  <text x="868" y="273" text-anchor="middle" class="pill-txt" fill="#FFFFFF">SAC-Shield (+FS11/20 &amp; Raw)</text>

  <rect x="728" y="294" width="264" height="72" rx="5" fill="#FFFFFF" stroke="{sem['border_subtle']}" stroke-width="1.0" />
  <text x="860" y="316" text-anchor="middle" class="body-dark">Archive: 378 jobs · 32,600 ep.</text>
  <text x="860" y="337" text-anchor="middle" class="body-txt">Obs-only: 262 jobs · 31,600 ep.</text>
  <text x="860" y="357" text-anchor="middle" class="body-txt">10 seeds · 48k/200k · API-isolated</text>

  <!-- c2: Evaluation Telemetry Box -->
  <g filter="url(#softShadow)">
    <rect x="716" y="400" width="288" height="96" rx="8" fill="{sem['context_band']}" stroke="{sem['ink_primary']}" stroke-width="1.3" />
  </g>
  <text x="728" y="421" class="card-title">Statistical &amp; Tail-Risk Metrics</text>
  <text x="728" y="442" class="body-txt">• Profit (k€), ES₀₅, Crossed 95% CI</text>
  <text x="728" y="463" class="body-txt">• Exact Int Viol %, ES₉₅, Crash %</text>
  <text x="728" y="484" class="body-txt">• Intv %, Infer ms, Solver Fail %</text>

  <!-- INTER-ZONE PLANAR SIGNAL BUSES -->
  <line x1="314" y1="96" x2="354" y2="96" stroke="{sem['baseline_2']}" stroke-width="2.0" marker-end="url(#arrNavy)" />

  <line x1="314" y1="240" x2="354" y2="240" stroke="{sem['accent_secondary']}" stroke-width="2.0" marker-end="url(#arrDark)" />
  <text x="336" y="231" text-anchor="middle" class="arrow-lbl" fill="{sem['ink_primary']}">y, gas</text>

  <line x1="358" y1="290" x2="318" y2="290" stroke="{sem['primary_proposed']}" stroke-width="2.0" marker-end="url(#arrTeal)" />
  <text x="336" y="310" text-anchor="middle" class="arrow-lbl" fill="{sem['primary_proposed']}">u<tspan dy="2.5" font-size="10.5">ramp</tspan></text>

  <line x1="662" y1="152" x2="712" y2="152" stroke="{sem['ink_primary']}" stroke-width="2.1" marker-end="url(#arrDark)" />
  <text x="689" y="142" text-anchor="middle" class="arrow-lbl" fill="{sem['ink_primary']}">obs</text>
  <text x="689" y="171" text-anchor="middle" class="arrow-lbl" fill="{sem['ink_secondary']}">spec</text>

  <line x1="716" y1="296" x2="666" y2="296" stroke="{sem['ink_secondary']}" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arrMuted)" />
  <text x="689" y="286" text-anchor="middle" class="arrow-lbl" fill="{sem['ink_secondary']}">direct</text>

  <circle cx="690" cy="296" r="3.5" fill="#B4690E" />
  <path d="M 690 296 L 690 426 L 666 426" fill="none" stroke="#B4690E" stroke-width="2.2" marker-end="url(#arrAmber)" />
  <rect x="668" y="340" width="44" height="36" rx="3" fill="#FFFFFF" />
  <text x="690" y="355" text-anchor="middle" class="arrow-lbl" fill="#8C4E00">shield</text>
  <text x="690" y="371" text-anchor="middle" class="arrow-lbl" fill="#8C4E00">a<tspan dy="2.5" font-size="10.5">raw</tspan></text>

  <line x1="662" y1="468" x2="712" y2="468" stroke="#B4690E" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arrAmber)" />
  <rect x="666" y="474" width="46" height="19" rx="3" fill="#FFFFFF" />
  <text x="689" y="488" text-anchor="middle" class="arrow-lbl" fill="#8C4E00">intv %</text>

  <line x1="860" y1="378" x2="860" y2="396" stroke="{sem['ink_primary']}" stroke-width="1.8" marker-end="url(#arrDark)" />

  <!-- BOTTOM ISOLATED PRIVILEGED BAND -->
  <line x1="16" y1="520" x2="116" y2="520" stroke="{sem['baseline_1']}" stroke-width="1.3" stroke-dasharray="6 4" />
  <line x1="144" y1="520" x2="232" y2="520" stroke="{sem['baseline_1']}" stroke-width="1.3" stroke-dasharray="6 4" />
  <line x1="788" y1="520" x2="876" y2="520" stroke="{sem['baseline_1']}" stroke-width="1.3" stroke-dasharray="6 4" />
  <line x1="904" y1="520" x2="1004" y2="520" stroke="{sem['baseline_1']}" stroke-width="1.3" stroke-dasharray="6 4" />

  <rect x="218" y="509" width="584" height="22" rx="4" fill="#FFFFFF" />
  <text x="510" y="525" text-anchor="middle" class="arrow-lbl" fill="{sem['baseline_1']}">PRIVILEGED PATHS · act_privileged(obs, env) &amp; OFFLINE LP REPLAY</text>

  <g filter="url(#softShadow)">
    <rect x="196" y="542" width="628" height="88" rx="8" fill="{sem['baseline_1_tint']}" stroke="{sem['baseline_1']}" stroke-width="1.5" stroke-dasharray="6 3" />
  </g>
  <text x="214" y="569" font-size="22" fill="{ctrl['NMPC-Oracle']['color']}">★</text>
  <text x="238" y="567" class="card-title" fill="{ctrl['NMPC-Oracle']['color']}">NMPC-Oracle <tspan font-weight="400" fill="{sem['ink_secondary']}">(P03: H ∈ {{4, 12}} · bc / L-BFGS-B)</tspan> + Offline Fixed-Feed LP</text>
  <text x="214" y="592" class="body-dark" fill="{sem['baseline_1']}">Oracle: act_privileged(obs, env) · LP: standalone 240-step HiGHS + replay</text>
  <text x="214" y="614" class="body-txt">Realistic controllers receive act(obs, spec) only (TypeError on Env input)</text>

  <path d="M 130 496 L 130 586 L 192 586" fill="none" stroke="{sem['baseline_1']}" stroke-width="2.0" stroke-dasharray="5 3" marker-end="url(#arrTerra)" />
  <text x="120" y="578" text-anchor="end" class="arrow-lbl" fill="{sem['baseline_1']}">exact 35-state</text>
  <text x="120" y="597" text-anchor="end" class="arrow-lbl" fill="{sem['baseline_1']}">+ preview</text>

  <path d="M 824 586 L 890 586 L 890 500" fill="none" stroke="{sem['baseline_1']}" stroke-width="2.0" stroke-dasharray="5 3" marker-end="url(#arrTerra)" />
  <text x="900" y="578" class="arrow-lbl" fill="{sem['baseline_1']}">privileged</text>
  <text x="900" y="597" class="arrow-lbl" fill="{sem['baseline_1']}">references</text>

</svg>
</body>
</html>
"""

    res = render_html_to_print(
        html_content=html,
        stem="fig1_architecture",
        width_mm=180.0,
        height_mm=115.06,
        dpi=450,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    build_fig1()
