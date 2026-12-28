"""Reproducible SoftwareX quickstart and verification demo for ADM1-Gym v0.3.0.

Demonstrates three core capabilities in a single deterministic run:
  1. BSM2-ADM1 38-target steady-state verification and instantaneous COD balance.
  2. Scalar vs. component-scaled vector ``atol`` stability on a 100-day OLR shock.
  3. API-isolated Gymnasium rollouts on ``ADM1-OLRShock-v0`` (comparing open-loop
     nominal feed, ``SafetyShieldWrapper``-wrapped nominal feed, ``PI``, and
     ``MPC``) and ``ADM1-CoDigestionAmmonia-v0`` (verifying v0.3.0 pH-anchored MPC).

Usage:
    python examples/softwarex_quickstart.py --no-plot
    python examples/softwarex_quickstart.py --plot fig3_quickstart.png --json-out quickstart_summary.json
    python examples/softwarex_quickstart.py --no-plot --full-codig
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

import adm1_gym  # noqa: F401
from adm1_gym import (
    ADM1Solver,
    EVAL_OOD_V15_FINAL_SEEDS,
    SafetyShieldWrapper,
    StrictObsOnlyWrapper,
)
from adm1_gym.controllers import PIController, RealisticMPCController
from adm1_gym.envs.wrappers import TRAINING_TELEMETRY_ALLOWLIST
from adm1_gym.model import (
    BSM2_INFLUENT,
    BSM2_INITIAL_STATE,
    BSM2_Q_IN,
    BSM2_STEADY_STATE_REF,
    DEFAULT_PARAMS,
    STATE_NAMES,
    adm1_rhs_numpy,
    compute_cod_balance,
    compute_observables,
)


def _shock_profile_100d() -> tuple[np.ndarray, np.ndarray]:
    n_steps = 400
    q_seq = np.array([BSM2_Q_IN * (1.0 + 0.30 * np.sin(2.0 * np.pi * k / 28.0)) for k in range(n_steps)])
    inf_seq = np.tile(BSM2_INFLUENT, (n_steps, 1))
    inf_seq[120:148, 0] += 15.0
    inf_seq[120:148, 13] += 40.0
    inf_seq[120:148, 15] += 15.0
    inf_seq[120:148, 24] = 0.020
    inf_seq[120:148, 25] = 0.045
    return q_seq, inf_seq


def verify_physics() -> dict[str, float]:
    solver = ADM1Solver(backend="numba_sdirk4", rtol=1e-9, atol=1e-11, max_steps=10000)
    res = solver.step(BSM2_INITIAL_STATE, 200.0, BSM2_Q_IN, BSM2_INFLUENT)
    if not res.success:
        raise RuntimeError(f"BSM2 steady-state integration failed: {res.error_msg}")
    obs = compute_observables(res.state)
    state_errs = [abs(float(res.state[i]) - float(BSM2_STEADY_STATE_REF[nm])) for i, nm in enumerate(STATE_NAMES)]
    sh_err = abs(obs["S_H_ion"] - BSM2_STEADY_STATE_REF["S_H_ion"])
    s_co2_err = abs(obs["S_co2"] - BSM2_STEADY_STATE_REF["S_co2"])
    s_nh4_err = abs(obs["S_nh4_ion"] - BSM2_STEADY_STATE_REF["S_nh4_ion"])
    max_38_err = max([*state_errs, sh_err, s_co2_err, s_nh4_err])
    dy = adm1_rhs_numpy(0.0, BSM2_INITIAL_STATE, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)
    cod = compute_cod_balance(BSM2_INITIAL_STATE, dy, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)
    return {
        "max_bsm2_abs_err": float(max_38_err),
        "sh_ion_abs_err": float(sh_err),
        "s_co2_abs_err": float(s_co2_err),
        "s_nh4_ion_abs_err": float(s_nh4_err),
        "steady_pH": float(obs["pH"]),
        "steady_q_ch4_stp": float(obs["q_ch4_stp"]),
        "inst_cod_rel_err": float(cod["cod_relative_error"]),
    }


def benchmark_vector_atol() -> list[dict[str, Any]]:
    q_seq, inf_seq = _shock_profile_100d()
    # Warm up Numba JIT
    warm = ADM1Solver(backend="numba_sdirk4", rtol=1e-6, atol_mode="component")
    warm.step(BSM2_INITIAL_STATE, 0.25, float(q_seq[0]), inf_seq[0])

    # High-accuracy reference trajectory
    s_ref = ADM1Solver(backend="numba_sdirk4", rtol=1e-9, atol_mode="component", max_steps=10000)
    y_ref = BSM2_INITIAL_STATE.copy()
    ref_ph = np.empty(400, dtype=np.float64)
    for k in range(400):
        r = s_ref.step(y_ref, 0.25, float(q_seq[k]), inf_seq[k])
        if not r.success:
            raise RuntimeError(f"Reference trajectory failed at step {k}: {r.error_msg}")
        y_ref = r.state
        ref_ph[k] = compute_observables(y_ref)["pH"]

    rows: list[dict[str, Any]] = []
    for backend, rtols in (("numba_sdirk4", (1e-4, 1e-5, 1e-6)), ("scipy_bdf", (1e-3, 1e-6))):
        for mode in ("scalar", "component"):
            for rtol in rtols:
                solver = ADM1Solver(
                    backend=backend,  # type: ignore[arg-type]
                    rtol=rtol,
                    atol=1e-2 * rtol if mode == "scalar" else None,
                    atol_mode=mode,  # type: ignore[arg-type]
                )
                y = BSM2_INITIAL_STATE.copy()
                nfev_tot = 0
                fails = 0
                max_ph_err = 0.0
                for k in range(400):
                    r = solver.step(y, 0.25, float(q_seq[k]), inf_seq[k])
                    nfev_tot += r.nfev
                    if not r.success:
                        fails += 1
                        break
                    y = r.state
                    max_ph_err = max(max_ph_err, abs(compute_observables(y)["pH"] - ref_ph[k]))
                rows.append(
                    {
                        "backend": backend,
                        "atol_mode": mode,
                        "rtol": rtol,
                        "failed_steps": fails,
                        "completed_steps": k + 1 if fails == 0 else k,
                        "nfev": nfev_tot,
                        "max_abs_pH_err": float(max_ph_err) if fails == 0 else None,
                    }
                )
    return rows


def rollout_olr_shock(seed: int) -> dict[str, dict[str, Any]]:
    """Run 4 API-isolated strategies on a single OOD OLRShock-v0 episode."""
    traces: dict[str, dict[str, Any]] = {}

    def _run(label: str, shielded: bool, ctrl: Any | None) -> None:
        raw = gym.make("ADM1-OLRShock-v0", split="eval_ood_v15_final").unwrapped
        spec = raw.public_spec()
        wrapped: gym.Env = SafetyShieldWrapper(raw) if shielded else raw
        env = StrictObsOnlyWrapper(wrapped, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
        obs, _ = env.reset(seed=seed)
        if ctrl is not None:
            ctrl.reset()

        # Exact nominal physical action: q_ad = 170 m3/d, alkali = 0.0 kmol/m3
        a_nom = spec.physical_to_action(spec.u_init_array()).astype(np.float32)

        days, ph_tr, vfa_tr, ch4_tr, shield_tr = [], [], [], [], []
        viol_steps = 0
        profit_eur = 0.0
        shield_steps = 0
        crashed = False

        for k in range(raw.n_steps):
            action = a_nom if ctrl is None else ctrl.act(obs, spec)
            obs, _, term, trunc, info = env.step(action)
            # True plant diagnostics read from unwrapped state purely for post-hoc plotting
            phys = compute_observables(raw._state, raw.params)
            days.append((k + 1) * raw.dt)
            ph_tr.append(float(phys["pH"]))
            vfa_tr.append(float(phys["vfa_tot"]))
            ch4_tr.append(float(phys["q_ch4_stp"]))
            intervened = bool(info.get("shield_intervened", False))
            shield_tr.append(1 if intervened else 0)
            if intervened:
                shield_steps += 1
            if bool(info.get("constraint_violation", False)):
                viol_steps += 1
            profit_eur += float(info.get("net_profit_eur", 0.0))
            if term:
                crashed = bool(info.get("crashed_souring", False) or info.get("crashed_solver", False))
                break
            if trunc:
                break

        eff_viol_steps = viol_steps + (raw.n_steps - len(days) if crashed else 0)
        traces[label] = {
            "steps": len(days),
            "crashed": crashed,
            "profit_keur": round(profit_eur / 1000.0, 2),
            "viol_pct": round(100.0 * eff_viol_steps / raw.n_steps, 2),
            "raw_viol_steps": viol_steps,
            "shield_pct": round(100.0 * shield_steps / max(len(days), 1), 2),
            "min_pH": round(min(ph_tr), 3),
            "max_vfa": round(max(vfa_tr), 3),
            "days": days,
            "pH": ph_tr,
            "vfa": vfa_tr,
            "q_ch4": ch4_tr,
            "shield": shield_tr,
        }

    _run("Nominal (unshielded)", False, None)
    _run("Shield-Only (Nom.)", True, None)
    _run("PI", False, PIController("OLRShock-v0"))
    _run("MPC", False, RealisticMPCController("OLRShock-v0"))
    return traces


def verify_codigestion_mpc_fix(seed: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label, anchor in (("MPC_v0.2_unanchored", False), ("MPC_v0.3_ph_anchored", True)):
        raw = gym.make("ADM1-CoDigestionAmmonia-v0", split="eval_ood_v15_final").unwrapped
        spec = raw.public_spec()
        env = StrictObsOnlyWrapper(raw)
        obs, _ = env.reset(seed=seed)
        ctrl = RealisticMPCController("CoDigestionAmmonia-v0", anchor_ph=anchor)
        ctrl.reset()
        viols = 0
        steps_taken = 0
        crashed = False
        min_ph = 14.0
        for _ in range(raw.n_steps):
            act = ctrl.act(obs, spec)
            obs, _, term, trunc, info = env.step(act)
            steps_taken += 1
            phys = compute_observables(raw._state, raw.params)
            min_ph = min(min_ph, float(phys["pH"]))
            if bool(info.get("constraint_violation", False)):
                viols += 1
            if term:
                crashed = True
                break
            if trunc:
                break
        eff_viols = viols + (raw.n_steps - steps_taken if crashed else 0)
        out[label] = {
            "viol_pct": round(100.0 * eff_viols / raw.n_steps, 2),
            "min_pH": round(min_ph, 3),
        }
    return out


def verify_codigestion_mpc_suite(seeds: tuple[int, ...]) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for label, anchor in (("MPC_v0.2_unanchored", False), ("MPC_v0.3_ph_anchored", True)):
        viol_rates: list[float] = []
        profits: list[float] = []
        min_phs: list[float] = []
        crashes = 0
        breached_eps = 0
        for sd in seeds:
            raw = gym.make("ADM1-CoDigestionAmmonia-v0", split="eval_ood_v15_final").unwrapped
            spec = raw.public_spec()
            env = StrictObsOnlyWrapper(raw, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
            obs, _ = env.reset(seed=int(sd))
            ctrl = RealisticMPCController("CoDigestionAmmonia-v0", anchor_ph=anchor)
            ctrl.reset()
            viols = 0
            steps_taken = 0
            profit_eur = 0.0
            min_ph = 14.0
            crashed = False
            for _ in range(raw.n_steps):
                act = ctrl.act(obs, spec)
                obs, _, term, trunc, info = env.step(act)
                steps_taken += 1
                phys = compute_observables(raw._state, raw.params)
                min_ph = min(min_ph, float(phys["pH"]))
                profit_eur += float(info.get("net_profit_eur", 0.0))
                if bool(info.get("constraint_violation", False)):
                    viols += 1
                if term:
                    crashed = bool(info.get("crashed_souring", False) or info.get("crashed_solver", False))
                    break
                if trunc:
                    break
            eff_viols = viols + (raw.n_steps - steps_taken if crashed else 0)
            viol_rates.append(100.0 * eff_viols / raw.n_steps)
            profits.append(profit_eur / 1000.0)
            min_phs.append(min_ph)
            if eff_viols > 0:
                breached_eps += 1
            if crashed:
                crashes += 1
        out[label] = {
            "n_episodes": len(seeds),
            "mean_viol_pct": round(float(np.mean(viol_rates)), 2),
            "breached_episodes": breached_eps,
            "crashes": crashes,
            "min_pH": round(float(min(min_phs)), 3),
            "mean_profit_keur": round(float(np.mean(profits)), 2),
        }
    return out


def save_plot(traces: dict[str, dict[str, Any]], out_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "\nSkipping plot: matplotlib is not installed. "
            'Install optional plotting tools with `pip install -e ".[dev]"` or pass `--no-plot`.'
        )
        return False

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
        }
    )

    styles = {
        "Nominal (unshielded)": ("#C0392B", "--", 1.5),
        "Shield-Only (Nom.)": ("#2E86AB", "-", 1.6),
        "PI": ("#1B9E77", "-.", 1.5),
        "MPC": ("#D95F02", ":", 1.8),
    }

    fig, axes = plt.subplots(3, 1, figsize=(6.8, 5.4), sharex=True, constrained_layout=True)

    for label, tr in traces.items():
        color, ls, lw = styles[label]
        d = tr["days"]
        axes[0].plot(d, tr["pH"], color=color, linestyle=ls, linewidth=lw, label=label)
        axes[1].plot(d, tr["vfa"], color=color, linestyle=ls, linewidth=lw)
        axes[2].plot(d, tr["q_ch4"], color=color, linestyle=ls, linewidth=lw)

    # Shade Shield-Only active intervention windows on panel (a)
    sh = traces["Shield-Only (Nom.)"]
    for idx, flag in enumerate(sh["shield"]):
        if flag:
            t0 = sh["days"][idx] - 0.25
            axes[0].axvspan(t0, sh["days"][idx], color="#2E86AB", alpha=0.10, linewidth=0)

    axes[0].axhline(6.6, color="#444444", linestyle=":", linewidth=1.0, label="Safety limit")
    axes[0].set_ylabel("Reactor pH [-]")
    axes[0].set_title("(a) Reactor pH under OOD OLR shock (shaded: Shield-Only interventions)", loc="left")
    axes[0].set_ylim(4.4, 7.8)
    axes[0].grid(alpha=0.25, linewidth=0.6)
    axes[0].legend(ncol=2, loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)

    axes[1].axhline(1.5, color="#444444", linestyle=":", linewidth=1.0)
    axes[1].set_ylabel(r"Total VFA [$\mathrm{kg\,COD/m^3}$]")
    axes[1].set_title("(b) Volatile fatty acid accumulation", loc="left")
    axes[1].set_ylim(0.0, 6.0)
    axes[1].grid(alpha=0.25, linewidth=0.6)

    axes[2].set_ylabel(r"$\mathrm{CH_4}$ flow [$\mathrm{Nm^3/d}$]")
    axes[2].set_xlabel("Time [days]")
    axes[2].set_title("(c) Dry STP methane production", loc="left")
    axes[2].grid(alpha=0.25, linewidth=0.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    if out_path.suffix.lower() == ".png":
        fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="ADM1-Gym reproducible quickstart demo")
    parser.add_argument("--seed", type=int, default=int(EVAL_OOD_V15_FINAL_SEEDS[0]), help="OOD episode seed")
    parser.add_argument("--plot", type=Path, default=Path("quickstart_olr_shock.png"), help="Output figure path")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib figure generation")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    parser.add_argument(
        "--full-codig",
        action="store_true",
        help="Also run all 30 OOD CoDigestionAmmonia-v0 seeds and two-endpoint COD/C/N mass-balance checks",
    )
    args = parser.parse_args()

    phys = verify_physics()
    atol_rows = benchmark_vector_atol()
    traces = rollout_olr_shock(args.seed)
    codig_seed = int(EVAL_OOD_V15_FINAL_SEEDS[1])
    codig = verify_codigestion_mpc_fix(codig_seed)

    print(f"=== ADM1-Gym v{adm1_gym.__version__} Quickstart Verification ===")
    print(
        f"BSM2 38-target max |err| = {phys['max_bsm2_abs_err']:.2e}, "
        f"pH = {phys['steady_pH']:.4f}, inst. COD rel err = {phys['inst_cod_rel_err']:.2e}"
    )
    print("\n100-day OLR shock: scalar vs. component-scaled vector atol")
    for r in atol_rows:
        err_s = "FAIL" if r["max_abs_pH_err"] is None else f"{r['max_abs_pH_err']:.2e}"
        print(
            f"  {r['backend']:<13} mode={r['atol_mode']:<9} rtol={r['rtol']:.0e}  "
            f"steps={r['completed_steps']:>3}/400  fails={r['failed_steps']}  "
            f"nfev={r['nfev']:>7d}  max|dpH|={err_s}"
        )

    print(f"\nADM1-OLRShock-v0 OOD rollout (seed={args.seed}, StrictObsOnlyWrapper)")
    for label, tr in traces.items():
        print(
            f"  {label:<21} steps={tr['steps']:>3}  profit={tr['profit_keur']:>6.2f} kEUR  "
            f"viol={tr['viol_pct']:>5.2f}%  shield={tr['shield_pct']:>5.2f}%  "
            f"min_pH={tr['min_pH']:.3f}  max_VFA={tr['max_vfa']:.3f}  crashed={tr['crashed']}"
        )

    print(f"\nADM1-CoDigestionAmmonia-v0 OOD MPC pH-anchoring check (seed={codig_seed})")
    for label, rec in codig.items():
        print(f"  {label:<22} viol={rec['viol_pct']:>5.2f}%  min_pH={rec['min_pH']:.3f}")

    full_codig: dict[str, dict[str, float | int]] | None = None
    conservation_rows: list[dict[str, Any]] | None = None
    if args.full_codig:
        from adm1_gym.evaluation.conservation_addendum import run_two_endpoint_mass_balance_refinement

        conservation_rows = run_two_endpoint_mass_balance_refinement()
        max_cod = max(r["max_inst_cod_rel_err"] for r in conservation_rows)
        max_c = max(r["max_inst_c_rel_err"] for r in conservation_rows)
        max_n = max(r["max_inst_n_rel_err"] for r in conservation_rows)
        print(
            f"\nTwo-endpoint shock conservation (n_sub=5,10,20): "
            f"max COD={max_cod:.2e}, C={max_c:.2e}, N={max_n:.2e}"
        )
        full_codig = verify_codigestion_mpc_suite(tuple(int(s) for s in EVAL_OOD_V15_FINAL_SEEDS))
        print("\nADM1-CoDigestionAmmonia-v0 full 30-seed OOD MPC pH-anchoring verification")
        for label, rec in full_codig.items():
            print(
                f"  {label:<22} mean_viol={rec['mean_viol_pct']:>5.2f}%  "
                f"breached={rec['breached_episodes']}/{rec['n_episodes']}  "
                f"crashes={rec['crashes']}  min_pH={rec['min_pH']:.3f}  "
                f"mean_profit={rec['mean_profit_keur']:.2f} kEUR"
            )

    if not args.no_plot:
        if save_plot(traces, args.plot):
            print(f"\nSaved quickstart figure to {args.plot}")

    if args.json_out is not None:
        compact_traces = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("days", "pH", "vfa", "q_ch4", "shield")}
            for k, v in traces.items()
        }
        payload: dict[str, Any] = {
            "version": adm1_gym.__version__,
            "seed": args.seed,
            "physics": phys,
            "vector_atol": atol_rows,
            "olr_shock": compact_traces,
            "codigestion_mpc": codig,
        }
        if full_codig is not None:
            payload["codigestion_mpc_30seed"] = full_codig
        if conservation_rows is not None:
            payload["two_endpoint_conservation"] = conservation_rows
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
