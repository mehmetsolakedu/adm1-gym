#!/usr/bin/env python3
"""Reproducible statistical addendum for ADM1-Gym v0.2.0 (strictly read-only on results_v1_5/).

Produces `submission_ems_v1_5/extra_validation/statistical_addendum_v0_2_0.json` containing:
  1. Exploratory paired episode comparison & discordant-pair decomposition for MPC (P02) vs MPC-v1
     on CoDigestionAmmonia-v0 (explicitly labeled exploratory; B=20,000, seed=2026).
  2. Bootstrap convention sensitivity audit across all 366 archived contrasts in
     `results_v1_5/crossed_bootstrap_v1_5.json`, comparing the primary inclusive sign-tail
     two-way crossed cluster bootstrap against a null-centered absolute-deviation bootstrap
     using the exact same resampling multiplicities and Holm-Bonferroni families.
  3. Per-seed exact <=2.0% compliance counts alongside aggregate exact compliance for every
     10-seed RL configuration, separating aggregate compliance from seed-level reliability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adm1_gym.evaluation.metrics import holm_bonferroni


def _crossed_both_conventions(
    diff_matrix: np.ndarray,
    n_boot: int = 20_000,
    seed: int = 2026,
    scale: float = 1.0,
) -> dict[str, float]:
    """Compute sign-tail (primary) and null-centered |T_b - T_obs| >= |T_obs| p-values on identical draws."""
    arr = np.asarray(diff_matrix)
    n_s, n_e = arr.shape
    scale_f = float(scale)
    rng = np.random.default_rng(int(seed))

    m_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=int(n_boot))
    m_e = rng.multinomial(n_e, np.full(n_e, 1.0 / n_e), size=int(n_boot))

    if np.issubdtype(arr.dtype, np.integer):
        D_int = arr.astype(np.int64, copy=False)
        obs_sum = int(np.sum(D_int))
        obs_mean = float(obs_sum) * (scale_f / float(n_s * n_e))
        boot_sums = np.einsum("bi,ij,bj->b", m_s.astype(np.int64), D_int, m_e.astype(np.int64))
        if scale_f >= 0.0:
            n_le = int(np.sum(boot_sums <= 0))
            n_ge = int(np.sum(boot_sums >= 0))
        else:
            n_le = int(np.sum(boot_sums >= 0))
            n_ge = int(np.sum(boot_sums <= 0))
        # Exact integer null-centered absolute-deviation comparison:
        # |boot_mean - obs_mean| >= |obs_mean|  <=>  |boot_sums - obs_sum| >= |obs_sum|
        n_nc = int(np.sum(np.abs(boot_sums - obs_sum) >= abs(obs_sum)))
    else:
        D = arr.astype(np.float64, copy=False)
        obs_mean = float(np.mean(D)) * scale_f
        w_s = m_s.astype(np.float64) / float(n_s)
        w_e = m_e.astype(np.float64) / float(n_e)
        boot_means = np.einsum("bi,ij,bj->b", w_s, D, w_e) * scale_f
        n_le = int(np.sum(boot_means <= 0.0))
        n_ge = int(np.sum(boot_means >= 0.0))
        n_nc = int(np.sum(np.abs(boot_means - obs_mean) >= abs(obs_mean)))

    p_le = float((n_le + 1) / (int(n_boot) + 1))
    p_ge = float((n_ge + 1) / (int(n_boot) + 1))
    p_sign_tail = min(1.0, 2.0 * min(p_le, p_ge))
    p_null_centered = float((n_nc + 1) / (int(n_boot) + 1))
    return {
        "mean_diff": obs_mean,
        "p_sign_tail": p_sign_tail,
        "p_null_centered": p_null_centered,
    }


def compute_mpc_p02_exploratory(ep_df: pd.DataFrame, n_boot: int = 20_000, seed: int = 2026) -> dict[str, Any]:
    """Reproduce exploratory paired MPC (P02) vs MPC-v1 analysis on CoDigestionAmmonia-v0."""
    out: dict[str, Any] = {
        "status": "exploratory",
        "description": (
            "Paired episode comparison of yield-adaptive MPC (P02) minus legacy MPC-v1 on "
            "CoDigestionAmmonia-v0, sorted by episode_seed; paired episode percentile bootstrap "
            "with numpy.random.default_rng(2026) and B=20,000 resamples."
        ),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resample_method": "numpy.random.default_rng(2026).integers(0, n_episodes, size=(n_boot, n_episodes))",
        "ci_convention": "percentile_95",
        "splits": {},
    }
    for sp in ("eval_ood_v15_final", "eval_ood", "eval_id"):
        sub = ep_df[(ep_df["scenario"] == "CoDigestionAmmonia-v0") & (ep_df["split"] == sp)]
        p02 = sub[(sub["controller"] == "MPC") & (sub["budget_tag"] == "det")].sort_values("episode_seed")
        v1 = sub[(sub["controller"] == "MPC-v1") & (sub["budget_tag"] == "det")].sort_values("episode_seed")
        merged = p02.merge(v1, on="episode_seed", suffixes=("_p02", "_v1"))
        diffs_keur = (merged["net_profit_eur_p02"].to_numpy() - merged["net_profit_eur_v1"].to_numpy()) / 1000.0
        n_ep = len(diffs_keur)

        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n_ep, size=(int(n_boot), n_ep))
        boot_means = diffs_keur[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

        c_p02 = merged["crashed_p02"].astype(bool).to_numpy()
        c_v1 = merged["crashed_v1"].astype(bool).to_numpy()
        avoided_mask = c_v1 & (~c_p02)
        new_crash_mask = (~c_v1) & c_p02
        discordant_mask = avoided_mask | new_crash_mask
        concordant_mask = ~discordant_mask

        total_diff = float(np.sum(diffs_keur))
        disc_diff = float(np.sum(diffs_keur[discordant_mask]))
        conc_diff = float(np.sum(diffs_keur[concordant_mask]))

        discordant_rows = []
        for _, row in merged[discordant_mask].iterrows():
            d_k = float(row["net_profit_eur_p02"] - row["net_profit_eur_v1"]) / 1000.0
            discordant_rows.append(
                {
                    "episode_seed": int(row["episode_seed"]),
                    "mpc_v1_crashed": bool(row["crashed_v1"]),
                    "mpc_p02_crashed": bool(row["crashed_p02"]),
                    "profit_diff_keur": d_k,
                }
            )

        out["splits"][sp] = {
            "n_episodes": int(n_ep),
            "episode_seed_order": [int(s) for s in merged["episode_seed"].tolist()],
            "mpc_v1_crashes": int(np.sum(c_v1)),
            "mpc_p02_crashes": int(np.sum(c_p02)),
            "avoided_crashes": int(np.sum(avoided_mask)),
            "newly_occurring_crashes": int(np.sum(new_crash_mask)),
            "net_crash_reduction": int(np.sum(c_v1) - np.sum(c_p02)),
            "mean_diff_keur": float(np.mean(diffs_keur)),
            "median_diff_keur": float(np.median(diffs_keur)),
            "bootstrap_ci_low_keur": float(ci_lo),
            "bootstrap_ci_high_keur": float(ci_hi),
            "aggregate_diff_keur": total_diff,
            "discordant_pairs_count": int(np.sum(discordant_mask)),
            "discordant_pairs_diff_keur": disc_diff,
            "discordant_pairs_share_pct": (100.0 * disc_diff / total_diff) if abs(total_diff) > 1e-12 else None,
            "concordant_pairs_count": int(np.sum(concordant_mask)),
            "concordant_pairs_diff_keur": conc_diff,
            "concordant_pairs_share_pct": (100.0 * conc_diff / total_diff) if abs(total_diff) > 1e-12 else None,
            "discordant_episodes": discordant_rows,
        }
    return out


def compute_bootstrap_sensitivity(
    ep_df: pd.DataFrame,
    archived_boot: list[dict[str, Any]],
    n_boot: int = 20_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare archived primary sign-tail Holm p-values against null-centered |T_b - T_obs| >= |T_obs|."""
    # Group archived contrasts by exact family preserving original order
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for row in archived_boot:
        by_fam.setdefault(row["family"], []).append(row)

    max_primary_diff = 0.0
    all_rows: list[dict[str, Any]] = []
    flips_all: list[dict[str, Any]] = []
    flips_final_ood: list[dict[str, Any]] = []

    for fname, items in by_fam.items():
        p_st_raw: list[float] = []
        p_nc_raw: list[float] = []
        for it in items:
            scen = it["scenario"]
            sp = it["split"]
            metric = it["metric"]
            a_ctrl, a_btag = it["a"].rsplit("@", 1)
            b_ctrl, b_btag = it["b"].rsplit("@", 1)

            sub = ep_df[(ep_df["scenario"] == scen) & (ep_df["split"] == sp)]
            ga = sub[(sub["controller"] == a_ctrl) & (sub["budget_tag"] == a_btag)]
            gb = sub[(sub["controller"] == b_ctrl) & (sub["budget_tag"] == b_btag)]

            use_int = metric == "violation_rate_pct"
            val_col = "eff_viol_steps" if use_int else metric
            dtype = np.int64 if use_int else np.float64
            scale = (100.0 / float(ga["planned_steps"].iloc[0])) if use_int else 1.0

            piv_a = ga.pivot(index="seed", columns="episode_seed", values=val_col).sort_index().sort_index(axis=1)
            piv_b = gb.pivot(index="seed", columns="episode_seed", values=val_col).sort_index().sort_index(axis=1)
            common_eps = piv_a.columns.intersection(piv_b.columns)
            piv_a = piv_a[common_eps]
            piv_b = piv_b[common_eps]

            if len(piv_a) == len(piv_b) and list(piv_a.index) == list(piv_b.index):
                diff = piv_a.to_numpy(dtype=dtype) - piv_b.to_numpy(dtype=dtype)
            elif len(piv_b) == 1:
                diff = piv_a.to_numpy(dtype=dtype) - piv_b.to_numpy(dtype=dtype)[0:1, :]
            else:
                diff = piv_a.to_numpy(dtype=dtype)[0:1, :] - piv_b.to_numpy(dtype=dtype)

            res = _crossed_both_conventions(diff, n_boot=n_boot, seed=seed, scale=scale)
            p_st_raw.append(res["p_sign_tail"])
            p_nc_raw.append(res["p_null_centered"])

        p_st_holm = holm_bonferroni(p_st_raw)
        p_nc_holm = holm_bonferroni(p_nc_raw)

        for it, ps_r, ps_h, pn_r, pn_h in zip(items, p_st_raw, p_st_holm, p_nc_raw, p_nc_holm):
            max_primary_diff = max(max_primary_diff, abs(ps_h - float(it["p_holm"])))
            sig_primary = ps_h < 0.05
            sig_nc = pn_h < 0.05
            rec = {
                "split": it["split"],
                "family": fname,
                "scenario": it["scenario"],
                "metric": it["metric"],
                "a": it["a"],
                "b": it["b"],
                "mean_diff": float(it["mean_diff"]),
                "p_sign_tail_raw": float(ps_r),
                "p_sign_tail_holm": float(ps_h),
                "p_null_centered_raw": float(pn_r),
                "p_null_centered_holm": float(pn_h),
                "sig_05_primary": bool(sig_primary),
                "sig_05_null_centered": bool(sig_nc),
                "decision_changed_05": bool(sig_primary != sig_nc),
            }
            all_rows.append(rec)
            if sig_primary != sig_nc:
                flips_all.append(rec)
                if it["split"] == "eval_ood_v15_final":
                    flips_final_ood.append(rec)

    final_ood_total = sum(1 for r in all_rows if r["split"] == "eval_ood_v15_final")
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "total_contrasts": len(all_rows),
        "total_families": len(by_fam),
        "max_abs_diff_vs_archived_primary_p_holm": float(max_primary_diff),
        "all_splits_decision_changes_at_05": len(flips_all),
        "final_ood_total_contrasts": int(final_ood_total),
        "final_ood_decision_changes_at_05": len(flips_final_ood),
        "final_ood_changed_contrasts": flips_final_ood,
        "all_changed_contrasts": flips_all,
    }


def compute_seed_level_compliance(ep_df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-training-seed exact <=2.0% compliance alongside aggregate compliance for RL runs."""
    rl_df = ep_df[ep_df["budget_tag"] != "det"].copy()
    records: list[dict[str, Any]] = []
    for (sp, scen, ctrl, btag), g in rl_df.groupby(["split", "scenario", "controller", "budget_tag"], sort=True):
        tot_v = int(g["eff_viol_steps"].sum())
        tot_n = int(g["planned_steps"].sum())
        agg_safe = bool(100 * tot_v <= 2 * tot_n)

        seed_rows = []
        n_comp = 0
        for s_id, sg in g.groupby("seed", sort=True):
            sv = int(sg["eff_viol_steps"].sum())
            sn = int(sg["planned_steps"].sum())
            s_safe = bool(100 * sv <= 2 * sn)
            if s_safe:
                n_comp += 1
            seed_rows.append(
                {
                    "seed": int(s_id),
                    "eff_viol_steps": sv,
                    "planned_steps": sn,
                    "viol_pct": float(100.0 * sv / sn),
                    "exact_safe_le_2pct": s_safe,
                }
            )
        records.append(
            {
                "split": str(sp),
                "scenario": str(scen),
                "controller": str(ctrl),
                "budget_tag": str(btag),
                "n_seeds": len(seed_rows),
                "n_compliant_seeds": int(n_comp),
                "aggregate_eff_viol_steps": tot_v,
                "aggregate_planned_steps": tot_n,
                "aggregate_viol_pct": float(100.0 * tot_v / tot_n),
                "aggregate_exact_safe_le_2pct": agg_safe,
                "seeds": seed_rows,
            }
        )

    # Extract key boundary & headline primary cases for fast manuscript lookup
    key_lookup = {}
    for rec in records:
        k = f"{rec['split']}|{rec['scenario']}|{rec['controller']}@{rec['budget_tag']}"
        if k in {
            "eval_id|DelayedVFA-v0|PPO-Lag@200k",
            "eval_id|DelayedVFA-v0|SAC-Shield@200k",
            "eval_id|DelayedVFA-v0|SAC-Shield-FS20@48k",
            "eval_ood_v15_final|OLRShock-v0|SAC-Shield@48k",
            "eval_ood_v15_final|OLRShock-v0|SAC-Shield@200k",
            "eval_ood_v15_final|CoDigestionAmmonia-v0|PPO-Lag@200k",
            "eval_ood_v15_final|CoDigestionAmmonia-v0|PPO-Lag-FixCost@200k",
            "eval_ood_v15_final|CoDigestionAmmonia-v0|SAC-Shield@200k",
            "eval_ood_v15_final|FlexBiogas-v0|PPO-Lag@200k",
            "eval_ood_v15_final|FlexBiogas-v0|PPO-Lag-FixCost@200k",
            "eval_ood_v15_final|FlexBiogas-v0|SAC-Shield@200k",
        }:
            key_lookup[k] = {
                "n_compliant_seeds": rec["n_compliant_seeds"],
                "n_seeds": rec["n_seeds"],
                "aggregate_viol_pct": rec["aggregate_viol_pct"],
                "aggregate_exact_safe_le_2pct": rec["aggregate_exact_safe_le_2pct"],
            }

    return {
        "n_rl_groups": len(records),
        "key_cases": key_lookup,
        "groups": records,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results_v1_5"
    out_path = root / "submission_ems_v1_5" / "extra_validation" / "statistical_addendum_v0_2_0.json"

    ep_df = pd.read_csv(res_dir / "benchmark_episodes_v1_5.csv")
    archived_boot = json.loads((res_dir / "crossed_bootstrap_v1_5.json").read_text())

    payload = {
        "schema_version": "0.2.0",
        "mpc_p02_exploratory_paired": compute_mpc_p02_exploratory(ep_df),
        "bootstrap_sensitivity_366": compute_bootstrap_sensitivity(ep_df, archived_boot),
        "seed_level_compliance": compute_seed_level_compliance(ep_df),
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False))

    bs = payload["bootstrap_sensitivity_366"]
    mpc_f = payload["mpc_p02_exploratory_paired"]["splits"]["eval_ood_v15_final"]
    print(f"Wrote {out_path}")
    print(
        f"MPC P02 OOD-final: mean={mpc_f['mean_diff_keur']:+.4f} k€, med={mpc_f['median_diff_keur']:+.4f} k€, "
        f"CI=[{mpc_f['bootstrap_ci_low_keur']:+.4f}, {mpc_f['bootstrap_ci_high_keur']:+.4f}], "
        f"avoided={mpc_f['avoided_crashes']}, new_crash={mpc_f['newly_occurring_crashes']}, "
        f"disc_share={mpc_f['discordant_pairs_share_pct']:.2f}%"
    )
    print(
        f"Bootstrap sensitivity: max_primary_diff={bs['max_abs_diff_vs_archived_primary_p_holm']:.2e}, "
        f"final_ood_changes={bs['final_ood_decision_changes_at_05']}/{bs['final_ood_total_contrasts']}, "
        f"all_changes={bs['all_splits_decision_changes_at_05']}/{bs['total_contrasts']}"
    )
    for r in bs["final_ood_changed_contrasts"]:
        print(
            f"  [FINAL-OOD FLIP] {r['scenario']} | {r['metric']} | {r['a']} vs {r['b']}: "
            f"p_st={r['p_sign_tail_holm']:.5f}, p_nc={r['p_null_centered_holm']:.5f}"
        )
    print("Key seed-level compliance:")
    for k, v in payload["seed_level_compliance"]["key_cases"].items():
        print(f"  {k}: {v['n_compliant_seeds']}/{v['n_seeds']} seeds (agg={v['aggregate_viol_pct']:.4f}%, safe={v['aggregate_exact_safe_le_2pct']})")


if __name__ == "__main__":
    main()
