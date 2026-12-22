#!/usr/bin/env python3
"""Full multi-seed parallel benchmark suite for ADM1-Gym.

Runs:
  - 4 standardized scenarios:
      ADM1-OLRShock-v0, ADM1-FlexBiogas-v0, ADM1-CoDigestionAmmonia-v0, ADM1-DelayedVFA-v0
  - 8 primary controllers (+ unshielded SAC-Shield raw-policy ablation):
      PI (Supervisory PI-Cascade), MPC (matched-obs reduced-model), NMPC-Oracle (H=4 upper bound),
      PPO, SAC, TD3, PPO-Lag (canonical CMDP PID-Lagrangian), SAC-Shield (+ SAC-Shield-Raw ablation)
  - 5 independent training seeds x 48,000 steps per RL algorithm, evaluated on 10 ID + 10 OOD episodes.
  - Persists deterministically sorted CSVs, JSON summaries, learning curves, trajectories, and metadata.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

import adm1_gym
from adm1_gym import EVAL_ID_SEEDS, EVAL_OOD_SEEDS, SCENARIO_REGISTRY
from adm1_gym.controllers import (
    build_classical_controller,
    evaluate_controller,
    evaluate_privileged_controller,
    train_rl_controller,
)
from adm1_gym.evaluation.metrics import aggregate_benchmark_table

RL_ALGOS: tuple[str, ...] = ("PPO", "SAC", "TD3", "PPO-Lag", "SAC-Shield")
CLASSICAL_CONTROLLERS: tuple[str, ...] = ("PI", "MPC", "NMPC-Oracle")
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
TOTAL_TIMESTEPS: int = 48_000


def _run_classical_job(env_id: str, ctrl_name: str) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ctrl = build_classical_controller(env_id, ctrl_name)
    if getattr(ctrl, "is_privileged", False):
        rows_id, traj_id = evaluate_privileged_controller(
            env_id, ctrl, "eval_id", EVAL_ID_SEEDS, record_first_trajectory=True
        )
        rows_ood, traj_ood = evaluate_privileged_controller(
            env_id, ctrl, "eval_ood", EVAL_OOD_SEEDS, record_first_trajectory=True
        )
    else:
        rows_id, traj_id = evaluate_controller(
            env_id, ctrl, "eval_id", EVAL_ID_SEEDS, use_shield=False, record_first_trajectory=True
        )
        rows_ood, traj_ood = evaluate_controller(
            env_id, ctrl, "eval_ood", EVAL_OOD_SEEDS, use_shield=False, record_first_trajectory=True
        )
    for r in rows_id + rows_ood:
        r["seed"] = 0
        r["train_wall_time_s"] = 0.0
        r["train_env_steps"] = 0.0
        r["final_lambda"] = float("nan")
    return {
        "job": f"{env_id}:{ctrl_name}",
        "episodes": rows_id + rows_ood,
        "curves": [],
        "trajectories": traj_id + traj_ood,
        "wall_s": time.perf_counter() - t0,
    }


def _run_rl_job(env_id: str, algo: str, seed: int, total_timesteps: int) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ctrl, train_stats, history = train_rl_controller(env_id, algo, seed=seed, total_timesteps=total_timesteps)
    use_shield = algo == "SAC-Shield"
    record_traj = seed == 0

    rows_id, traj_id = evaluate_controller(
        env_id, ctrl, "eval_id", EVAL_ID_SEEDS, use_shield=use_shield, record_first_trajectory=record_traj
    )
    rows_ood, traj_ood = evaluate_controller(
        env_id, ctrl, "eval_ood", EVAL_OOD_SEEDS, use_shield=use_shield, record_first_trajectory=record_traj
    )
    ep_rows = rows_id + rows_ood

    # For SAC-Shield, ALSO evaluate the raw learned policy WITHOUT the shield at test time
    # to separate learned policy safety from shield-enforced safety (zero extra training cost!).
    if use_shield:
        raw_id, _ = evaluate_controller(
            env_id, ctrl, "eval_id", EVAL_ID_SEEDS, use_shield=False,
            record_first_trajectory=False, label_override="SAC-Shield-Raw",
        )
        raw_ood, _ = evaluate_controller(
            env_id, ctrl, "eval_ood", EVAL_OOD_SEEDS, use_shield=False,
            record_first_trajectory=False, label_override="SAC-Shield-Raw",
        )
        ep_rows.extend(raw_id + raw_ood)

    for r in ep_rows:
        r["seed"] = int(seed)
        r["train_wall_time_s"] = float(train_stats["train_wall_time_s"])
        r["train_env_steps"] = float(train_stats["train_env_steps"])
        r["final_lambda"] = float(train_stats.get("final_lambda", np.nan))

    scenario = env_id.removeprefix("ADM1-")
    curves = [
        {
            "scenario": scenario,
            "controller": algo,
            "seed": int(seed),
            **pt,
        }
        for pt in history
    ]
    return {
        "job": f"{env_id}:{algo}:s{seed}",
        "episodes": ep_rows,
        "curves": curves,
        "trajectories": traj_id + traj_ood,
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Pre-warming Numba SDIRK4 cache...", flush=True)
    from adm1_gym.envs import get_bsm2_steady_state
    _ = get_bsm2_steady_state()

    max_workers = min(10, max(1, (os.cpu_count() or 4) - 2))
    env_ids = list(SCENARIO_REGISTRY.keys())
    print(
        f"Launching ADM1-Gym full benchmark on {max_workers} workers: "
        f"{len(env_ids)} scenarios x ({len(CLASSICAL_CONTROLLERS)} classical + "
        f"{len(RL_ALGOS)} RL x {len(TRAIN_SEEDS)} seeds @ {TOTAL_TIMESTEPS} steps)",
        flush=True,
    )

    t_start = time.perf_counter()
    all_episodes: list[dict[str, Any]] = []
    all_curves: list[dict[str, Any]] = []
    all_trajs: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for eid in env_ids:
            for cname in CLASSICAL_CONTROLLERS:
                futures.append(pool.submit(_run_classical_job, eid, cname))
        ordered_algos = ("SAC-Shield", "SAC", "TD3", "PPO", "PPO-Lag")
        for algo in ordered_algos:
            for eid in env_ids:
                for seed in TRAIN_SEEDS:
                    futures.append(pool.submit(_run_rl_job, eid, algo, seed, TOTAL_TIMESTEPS))

        total_jobs = len(futures)
        done_jobs = 0
        for fut in as_completed(futures):
            res = fut.result()
            done_jobs += 1
            all_episodes.extend(res["episodes"])
            all_curves.extend(res["curves"])
            all_trajs.extend(res["trajectories"])
            elapsed = time.perf_counter() - t_start
            print(
                f"[{done_jobs:3d}/{total_jobs}] {res['job']:38s} finished in {res['wall_s']:6.1f}s "
                f"(total elapsed {elapsed/60.0:5.1f}m)",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    ep_df = (
        pd.DataFrame(all_episodes)
        .sort_values(["scenario", "split", "controller", "seed", "episode_seed"])
        .reset_index(drop=True)
    )
    curve_df = (
        pd.DataFrame(all_curves)
        .sort_values(["scenario", "controller", "seed", "env_steps"])
        .reset_index(drop=True)
    )
    traj_df = (
        pd.DataFrame(all_trajs)
        .sort_values(["scenario", "split", "controller", "step"])
        .reset_index(drop=True)
    )
    summary_df = aggregate_benchmark_table(ep_df)

    ep_df.to_csv(out_dir / "benchmark_episodes.csv", index=False)
    curve_df.to_csv(out_dir / "learning_curves.csv", index=False)
    traj_df.to_csv(out_dir / "trajectories.csv", index=False)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    (out_dir / "benchmark_summary.json").write_text(summary_df.to_json(orient="records", indent=2))

    # Step-weighted global solver failure rate (unbiased under variable episode lengths)
    tot_steps = float(ep_df["steps"].sum())
    tot_fails = float(ep_df["solver_fails"].sum())
    global_fail_pct = 100.0 * tot_fails / max(tot_steps, 1.0)

    meta = {
        "package_version": adm1_gym.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "max_workers": max_workers,
        "scenarios": env_ids,
        "classical_controllers": list(CLASSICAL_CONTROLLERS),
        "rl_algorithms": list(RL_ALGOS),
        "ablation_controllers": ["SAC-Shield-Raw"],
        "train_seeds": list(TRAIN_SEEDS),
        "eval_id_seeds": list(EVAL_ID_SEEDS),
        "eval_ood_seeds": list(EVAL_OOD_SEEDS),
        "total_timesteps_per_rl_run": TOTAL_TIMESTEPS,
        "total_jobs": total_jobs,
        "total_wall_time_s": float(total_wall),
        "total_eval_steps": int(tot_steps),
        "total_eval_solver_failures": int(tot_fails),
        "global_step_weighted_solver_failure_rate_pct": float(global_fail_pct),
    }
    (out_dir / "benchmark_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"\nALL {total_jobs} BENCHMARK JOBS COMPLETED in {total_wall/60.0:.2f} minutes!")
    print(f"Step-weighted global solver failure rate: {global_fail_pct:.6f}% ({int(tot_fails)}/{int(tot_steps)} steps)")
    for split in ("eval_id", "eval_ood"):
        print(f"\n=== {split.upper()} Mean Net Profit (EUR) ===")
        piv_p = summary_df[summary_df["split"] == split].pivot(index="controller", columns="scenario", values="net_profit_eur_mean")
        print(piv_p.round(0).to_string())
        print(f"\n=== {split.upper()} Mean Violation Rate (%) ===")
        piv_v = summary_df[summary_df["split"] == split].pivot(index="controller", columns="scenario", values="violation_rate_pct_mean")
        print(piv_v.round(2).to_string())


if __name__ == "__main__":
    main()
