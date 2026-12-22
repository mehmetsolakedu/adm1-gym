#!/usr/bin/env python3
"""Shardable, reproducible ADM1-Gym v1.5 (v0.2.0) benchmark runner for E1, E2, E3, and preflight.

Outputs strictly to `results_v1_5/` (never touches v1 `results/`):
  - E1 (200 jobs): Matched 48k-checkpoint vs ~200k RL across 4 scenarios x 5 algos x 10 seeds:
      PPO (200,640), PPO-Lag (199,680, v1 cost), PPO-Lag-FixCost (199,680, binary PID cost),
      SAC (200,000), SAC-Shield (200,000 + SAC-Shield-Raw at 48k & 200k).
  - E2 (50 jobs): DelayedVFA-v0 memory ablation x 10 seeds:
      SAC-Shield-FS11, SAC-Shield-FS20 (+ Raw), PPO-Lag-FS11, PPO-Lag-FS20, RecurrentPPO.
  - E3 (32 classical/reference method-scenario configurations expanded into 128 scheduled jobs;
      standalone FlexBiogas fixed-feed HiGHS LP replay runs separately on shard 0):
      PI, MPC-v1, MPC (P02 fix), NMPC-Oracle 2x2 (H in {4,12} x opt in {block_coord,lbfgsb})
      + legacy v1 H4-bc reference.
  - Preflight: runs >= 960 on-policy (PPO, PPO-Lag-FixCost, RecurrentPPO) and >= 1,440 SAC
    steps on eval_id / eval_ood ONLY (never touches reserved eval_ood_v15_final!).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

import adm1_gym
from adm1_gym import (
    EVAL_ID_SEEDS,
    EVAL_OOD_SEEDS,
    EVAL_OOD_V15_FINAL_SEEDS,
    SCENARIO_REGISTRY,
)
from adm1_gym.controllers import (
    PPOLagrangianController,
    build_classical_controller,
    evaluate_controller,
    evaluate_privileged_controller,
    load_sb3_eval_controller,
    train_rl_controller,
)
from adm1_gym.evaluation.conservation_addendum import run_two_endpoint_mass_balance_refinement
from adm1_gym.evaluation.lp_ceiling import solve_flexbiogas_fixed_feed_lp

SPLIT_SEED_MAP: dict[str, tuple[int, ...]] = {
    "eval_id": EVAL_ID_SEEDS,
    "eval_ood": EVAL_OOD_SEEDS,
    "eval_ood_v15_final": EVAL_OOD_V15_FINAL_SEEDS,
}

E1_SPEC: list[dict[str, Any]] = [
    {"label": "PPO", "algo": "PPO", "total_steps": 200_640, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": False},
    {"label": "PPO-Lag", "algo": "PPO-Lag", "total_steps": 199_680, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": False},
    {"label": "PPO-Lag-FixCost", "algo": "PPO-Lag-FixCost", "total_steps": 199_680, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": True},
    {"label": "SAC", "algo": "SAC", "total_steps": 200_000, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": False},
    {"label": "SAC-Shield", "algo": "SAC-Shield", "total_steps": 200_000, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": False},
]

E2_SPEC: list[dict[str, Any]] = [
    {"label": "SAC-Shield-FS11", "algo": "SAC-Shield", "total_steps": 200_000, "ckpt_step": 48_000, "frame_stack": 11, "fix_trunc_cost": False},
    {"label": "SAC-Shield-FS20", "algo": "SAC-Shield", "total_steps": 200_000, "ckpt_step": 48_000, "frame_stack": 20, "fix_trunc_cost": False},
    {"label": "PPO-Lag-FS11", "algo": "PPO-Lag", "total_steps": 199_680, "ckpt_step": 48_000, "frame_stack": 11, "fix_trunc_cost": False},
    {"label": "PPO-Lag-FS20", "algo": "PPO-Lag", "total_steps": 199_680, "ckpt_step": 48_000, "frame_stack": 20, "fix_trunc_cost": False},
    {"label": "RecurrentPPO", "algo": "RecurrentPPO", "total_steps": 200_640, "ckpt_step": 48_000, "frame_stack": 1, "fix_trunc_cost": False},
]

E3_CLASSICAL_SPECS: list[dict[str, Any]] = [
    {"label": "PI", "name": "PI", "kwargs": {}},
    {"label": "MPC-v1", "name": "MPC-v1", "kwargs": {"use_yield_adaptation": False}},
    {"label": "MPC", "name": "MPC", "kwargs": {"use_yield_adaptation": True}},
    {"label": "NMPC-Oracle-v1-H4-bc", "name": "NMPC-Oracle", "kwargs": {"horizon": 4, "optimizer": "block_coord", "fix_terminal_horizon": False}},
    {"label": "NMPC-Oracle-H4-bc", "name": "NMPC-Oracle", "kwargs": {"horizon": 4, "optimizer": "block_coord", "fix_terminal_horizon": True}},
    {"label": "NMPC-Oracle-H4-lbfgsb", "name": "NMPC-Oracle", "kwargs": {"horizon": 4, "optimizer": "lbfgsb", "fix_terminal_horizon": True}},
    {"label": "NMPC-Oracle-H12-bc", "name": "NMPC-Oracle", "kwargs": {"horizon": 12, "optimizer": "block_coord", "fix_terminal_horizon": True}},
    {"label": "NMPC-Oracle-H12-lbfgsb", "name": "NMPC-Oracle", "kwargs": {"horizon": 12, "optimizer": "lbfgsb", "fix_terminal_horizon": True}},
]


def _eval_controller_across_splits(
    env_id: str,
    ctrl: Any,
    splits: tuple[str, ...],
    use_shield: bool,
    frame_stack: int,
    label: str,
    seed: int,
    budget_tag: str,
    train_wall_s: float,
    train_env_steps: float,
    final_lambda: float,
    experiment: str,
    seed_limit: int | None = None,
    explicit_seeds_by_split: dict[str, tuple[int, ...]] | None = None,
) -> list[dict[str, Any]]:
    rows_all: list[dict[str, Any]] = []
    for sp in splits:
        if explicit_seeds_by_split is not None and sp in explicit_seeds_by_split:
            seeds = explicit_seeds_by_split[sp]
        else:
            seeds = SPLIT_SEED_MAP[sp]
        if seed_limit is not None:
            seeds = seeds[:seed_limit]
        if getattr(ctrl, "is_privileged", False):
            rows, _ = evaluate_privileged_controller(
                env_id, ctrl, sp, seeds, record_first_trajectory=False, label_override=label
            )
        else:
            rows, _ = evaluate_controller(
                env_id,
                ctrl,
                sp,
                seeds,
                use_shield=use_shield,
                frame_stack=frame_stack,
                record_first_trajectory=False,
                label_override=label,
            )
        for r in rows:
            r["seed"] = int(seed)
            r["budget_tag"] = budget_tag
            r["experiment"] = experiment
            r["train_wall_time_s"] = float(train_wall_s)
            r["train_env_steps"] = float(train_env_steps)
            r["final_lambda"] = float(final_lambda)
            r["frame_stack"] = int(frame_stack)
        rows_all.extend(rows)
    return rows_all


def _run_rl_job(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    env_id = str(job["env_id"])
    algo = str(job["algo"])
    label = str(job["label"])
    seed = int(job["seed"])
    total_steps = int(job["total_steps"])
    ckpt_step = int(job["ckpt_step"])
    frame_stack = int(job["frame_stack"])
    fix_trunc_cost = bool(job["fix_trunc_cost"])
    splits = tuple(job["splits"])
    experiment = str(job["experiment"])
    seed_limit = job.get("seed_limit")
    keep_ckpt_dir = job.get("keep_ckpt_dir")

    tmp_dir = Path(keep_ckpt_dir) if keep_ckpt_dir else Path(tempfile.mkdtemp(prefix="adm1_v15_ckpt_"))
    try:
        ctrl_final, train_stats, history = train_rl_controller(
            env_id=env_id,
            algo=algo,
            seed=seed,
            total_timesteps=total_steps,
            frame_stack=frame_stack,
            fix_trunc_cost=fix_trunc_cost,
            checkpoint_steps=(ckpt_step,) if 0 < ckpt_step < total_steps else (),
            checkpoint_dir=tmp_dir,
            checkpoint_prefix=f"{env_id.removeprefix('ADM1-')}_{label}_s{seed}",
        )
        use_shield = algo == "SAC-Shield"
        ep_rows: list[dict[str, Any]] = []

        # Evaluate ~200k final model
        ep_rows.extend(
            _eval_controller_across_splits(
                env_id=env_id,
                ctrl=ctrl_final,
                splits=splits,
                use_shield=use_shield,
                frame_stack=frame_stack,
                label=label,
                seed=seed,
                budget_tag="200k" if total_steps >= 100_000 else f"{total_steps}",
                train_wall_s=float(train_stats["train_wall_time_s"]),
                train_env_steps=float(train_stats["train_env_steps"]),
                final_lambda=float(train_stats.get("final_lambda", np.nan)),
                experiment=experiment,
                seed_limit=seed_limit,
            )
        )
        if use_shield:
            ep_rows.extend(
                _eval_controller_across_splits(
                    env_id=env_id,
                    ctrl=ctrl_final,
                    splits=splits,
                    use_shield=False,
                    frame_stack=frame_stack,
                    label=f"{label}-Raw",
                    seed=seed,
                    budget_tag="200k" if total_steps >= 100_000 else f"{total_steps}",
                    train_wall_s=float(train_stats["train_wall_time_s"]),
                    train_env_steps=float(train_stats["train_env_steps"]),
                    final_lambda=float("nan"),
                    experiment=experiment,
                    seed_limit=seed_limit,
                )
            )

        # Evaluate matched 48k post-update checkpoint from disk
        ckpts = train_stats.get("checkpoints", {})
        if ckpt_step in ckpts:
            cinfo = ckpts[ckpt_step]
            if algo in ("PPO-Lag", "PPO-Lag-FixCost"):
                ctrl_48k = PPOLagrangianController.load_eval_checkpoint(cinfo["eval_path"])
                lam_48k = float(ctrl_48k.lam)
            else:
                ctrl_48k = load_sb3_eval_controller(
                    algo=algo,
                    env_id=env_id,
                    model_path=cinfo["model_path"],
                    vecnorm_path=cinfo["vecnorm_path"],
                    frame_stack=frame_stack,
                    name=label,
                )
                lam_48k = float("nan")

            actual_48k = float(cinfo.get("actual_steps", ckpt_step))
            ep_rows.extend(
                _eval_controller_across_splits(
                    env_id=env_id,
                    ctrl=ctrl_48k,
                    splits=splits,
                    use_shield=use_shield,
                    frame_stack=frame_stack,
                    label=label,
                    seed=seed,
                    budget_tag="48k" if ckpt_step == 48_000 else f"{ckpt_step}",
                    train_wall_s=float("nan"),
                    train_env_steps=actual_48k,
                    final_lambda=lam_48k,
                    experiment=experiment,
                    seed_limit=seed_limit,
                )
            )
            if use_shield:
                ep_rows.extend(
                    _eval_controller_across_splits(
                        env_id=env_id,
                        ctrl=ctrl_48k,
                        splits=splits,
                        use_shield=False,
                        frame_stack=frame_stack,
                        label=f"{label}-Raw",
                        seed=seed,
                        budget_tag="48k" if ckpt_step == 48_000 else f"{ckpt_step}",
                        train_wall_s=float("nan"),
                        train_env_steps=actual_48k,
                        final_lambda=float("nan"),
                        experiment=experiment,
                        seed_limit=seed_limit,
                    )
                )

        scenario = env_id.removeprefix("ADM1-")
        curves = [
            {
                "experiment": experiment,
                "scenario": scenario,
                "controller": label,
                "seed": seed,
                **pt,
            }
            for pt in history
        ]
        return {
            "job": f"{experiment}:{scenario}:{label}:s{seed}",
            "episodes": ep_rows,
            "curves": curves,
            "wall_s": time.perf_counter() - t0,
            "raw_binary_viols": train_stats.get("raw_binary_viols"),
            "pid_counted_viols": train_stats.get("pid_counted_viols"),
        }
    finally:
        if not keep_ckpt_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_classical_job(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    env_id = str(job["env_id"])
    label = str(job["label"])
    name = str(job["name"])
    kwargs = dict(job["kwargs"])
    splits = tuple(job["splits"])
    experiment = str(job["experiment"])
    seed_limit = job.get("seed_limit")
    explicit_seeds = job.get("explicit_seeds_by_split")
    chunk_tag = str(job.get("chunk_tag", ""))

    ctrl = build_classical_controller(env_id, name, **kwargs)
    rows = _eval_controller_across_splits(
        env_id=env_id,
        ctrl=ctrl,
        splits=splits,
        use_shield=False,
        frame_stack=1,
        label=label,
        seed=0,
        budget_tag="det",
        train_wall_s=0.0,
        train_env_steps=0.0,
        final_lambda=float("nan"),
        experiment=experiment,
        seed_limit=seed_limit,
        explicit_seeds_by_split=explicit_seeds,
    )
    return {
        "job": f"{experiment}:{env_id.removeprefix('ADM1-')}:{label}{chunk_tag}",
        "episodes": rows,
        "curves": [],
        "wall_s": time.perf_counter() - t0,
    }


def build_jobs(
    experiment: str,
    seeds: list[int],
    splits: tuple[str, ...],
    scenarios: list[str] | None = None,
    labels: list[str] | None = None,
    preflight: bool = False,
    keep_ckpt_dir: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_env_ids = list(SCENARIO_REGISTRY.keys())
    if scenarios:
        norm = {s if s.startswith("ADM1-") else f"ADM1-{s}" for s in scenarios}
        env_ids = [e for e in all_env_ids if e in norm]
    else:
        env_ids = all_env_ids

    rl_jobs: list[dict[str, Any]] = []
    cl_jobs: list[dict[str, Any]] = []

    if preflight:
        # Preflight covers real >= 960 on-policy updates AND >= 1,440 SAC (> learning_starts=1200)
        # Strictly on eval_id & eval_ood (NEVER touches reserved eval_ood_v15_final!)
        pf_splits = ("eval_id", "eval_ood")
        for spec in (
            {"label": "PPO", "algo": "PPO", "total_steps": 1920, "ckpt_step": 960, "frame_stack": 1, "fix_trunc_cost": False, "env_id": "ADM1-OLRShock-v0"},
            {"label": "PPO-Lag-FixCost", "algo": "PPO-Lag-FixCost", "total_steps": 1920, "ckpt_step": 960, "frame_stack": 1, "fix_trunc_cost": True, "env_id": "ADM1-DelayedVFA-v0"},
            {"label": "SAC-Shield", "algo": "SAC-Shield", "total_steps": 1440, "ckpt_step": 1260, "frame_stack": 1, "fix_trunc_cost": False, "env_id": "ADM1-OLRShock-v0"},
            {"label": "RecurrentPPO", "algo": "RecurrentPPO", "total_steps": 1920, "ckpt_step": 960, "frame_stack": 1, "fix_trunc_cost": False, "env_id": "ADM1-DelayedVFA-v0"},
            {"label": "SAC-Shield-FS11", "algo": "SAC-Shield", "total_steps": 1440, "ckpt_step": 1260, "frame_stack": 11, "fix_trunc_cost": False, "env_id": "ADM1-DelayedVFA-v0"},
        ):
            rl_jobs.append({**spec, "seed": 0, "splits": pf_splits, "experiment": "preflight", "seed_limit": 2, "keep_ckpt_dir": keep_ckpt_dir})
        for cs in (
            {"label": "PI", "name": "PI", "kwargs": {}, "env_id": "ADM1-FlexBiogas-v0"},
            {"label": "MPC", "name": "MPC", "kwargs": {"use_yield_adaptation": True}, "env_id": "ADM1-CoDigestionAmmonia-v0"},
            {"label": "NMPC-Oracle-H4-lbfgsb", "name": "NMPC-Oracle", "kwargs": {"horizon": 4, "optimizer": "lbfgsb", "fix_terminal_horizon": True}, "env_id": "ADM1-FlexBiogas-v0"},
        ):
            cl_jobs.append({**cs, "splits": ("eval_id",), "experiment": "preflight", "seed_limit": 1})
        return rl_jobs, cl_jobs

    if experiment in ("E1", "ALL"):
        for spec in E1_SPEC:
            if labels and spec["label"] not in labels:
                continue
            for eid in env_ids:
                for s in seeds:
                    rl_jobs.append({**spec, "env_id": eid, "seed": s, "splits": splits, "experiment": "E1", "keep_ckpt_dir": keep_ckpt_dir})

    if experiment in ("E2", "ALL"):
        for spec in E2_SPEC:
            if labels and spec["label"] not in labels:
                continue
            if "ADM1-DelayedVFA-v0" in env_ids:
                for s in seeds:
                    rl_jobs.append({**spec, "env_id": "ADM1-DelayedVFA-v0", "seed": s, "splits": splits, "experiment": "E2", "keep_ckpt_dir": keep_ckpt_dir})

    if experiment in ("E3", "ALL"):
        for cs in E3_CLASSICAL_SPECS:
            if labels and cs["label"] not in labels:
                continue
            is_h12 = int(cs["kwargs"].get("horizon", 0)) >= 12
            is_oracle = cs["name"] == "NMPC-Oracle"
            for eid in env_ids:
                if is_h12:
                    # Shard H=12 Oracle into 5-episode chunks so workers stay balanced with zero straggler tail
                    for sp in splits:
                        all_s = SPLIT_SEED_MAP[sp]
                        for c_i in range(0, len(all_s), 5):
                            chunk = all_s[c_i : c_i + 5]
                            cl_jobs.append(
                                {
                                    **cs,
                                    "env_id": eid,
                                    "splits": (sp,),
                                    "explicit_seeds_by_split": {sp: chunk},
                                    "chunk_tag": f":{sp}[{c_i}:{c_i+len(chunk)}]",
                                    "experiment": "E3",
                                }
                            )
                elif is_oracle:
                    for sp in splits:
                        cl_jobs.append({**cs, "env_id": eid, "splits": (sp,), "chunk_tag": f":{sp}", "experiment": "E3"})
                else:
                    cl_jobs.append({**cs, "env_id": eid, "splits": splits, "experiment": "E3"})

    # Longest-processing-time-first ordering so heavy SAC / H=12 Oracle jobs launch first across workers
    def _priority(item: tuple[str, dict[str, Any]]) -> int:
        kind, j = item
        if kind == "rl":
            lbl = str(j["label"])
            if "SAC" in lbl:
                return 0
            if "Recurrent" in lbl:
                return 1
            return 2
        if int(j["kwargs"].get("horizon", 0)) >= 12:
            return 0
        if j["name"] == "NMPC-Oracle":
            return 1
        return 3

    rl_jobs.sort(key=lambda j: _priority(("rl", j)))
    cl_jobs.sort(key=lambda j: _priority(("cl", j)))
    return rl_jobs, cl_jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="ADM1-Gym v1.5 (v0.2.0) benchmark runner")
    parser.add_argument("--experiment", choices=["E1", "E2", "E3", "E4", "ALL"], default="E4")
    parser.add_argument("--preflight", action="store_true", help="Run fast real-update preflight on eval_id/eval_ood only")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--splits", type=str, default="eval_id,eval_ood,eval_ood_v15_final")
    parser.add_argument("--scenarios", type=str, default="")
    parser.add_argument("--labels", type=str, default="")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results_v1_5")
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--run-lp", action="store_true", help="Also run FlexBiogas HiGHS LP ceiling")
    parser.add_argument("--run-p09", action="store_true", help="Also run P09 two-endpoint conservation check")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-warm Numba JIT once before process fork
    from adm1_gym.envs import get_bsm2_steady_state
    _ = get_bsm2_steady_state()

    raw_splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    splits = ("eval_id", "eval_ood") if args.preflight else raw_splits
    if args.experiment == "E4" and not args.preflight:
        # E4 standalone: P09 + LP on eval_id/eval_ood (never touches reserved eval_ood_v15_final)
        p09_rows = run_two_endpoint_mass_balance_refinement((5, 10, 20))
        lp_id = solve_flexbiogas_fixed_feed_lp("eval_id", EVAL_ID_SEEDS)
        lp_ood = solve_flexbiogas_fixed_feed_lp("eval_ood", EVAL_OOD_SEEDS)
        e4_out = {
            "p09_two_endpoint": p09_rows,
            "lp_eval_id": {k: v for k, v in lp_id.items() if k != "episodes"},
            "lp_eval_ood": {k: v for k, v in lp_ood.items() if k != "episodes"},
        }
        (out_dir / "e4_conservation_and_lp.json").write_text(json.dumps(e4_out, indent=2))
        print(json.dumps(e4_out, indent=2))
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()] or None
    labels = [x.strip() for x in args.labels.split(",") if x.strip()] or None

    rl_jobs, cl_jobs = build_jobs(
        experiment=args.experiment,
        seeds=seeds,
        splits=splits,
        scenarios=scenarios,
        labels=labels,
        preflight=args.preflight,
    )

    # Deterministic sharding across (cl_jobs + rl_jobs)
    combined = [("cl", j) for j in cl_jobs] + [("rl", j) for j in rl_jobs]
    shard_items = [item for idx, item in enumerate(combined) if idx % args.num_shards == args.shard_index]

    max_workers = args.workers if args.workers > 0 else max(1, min(len(shard_items), (os.cpu_count() or 4)))
    print(
        f"Running {len(shard_items)}/{len(combined)} jobs "
        f"(shard {args.shard_index}/{args.num_shards}, workers={max_workers}, out={out_dir})",
        flush=True,
    )

    t_start = time.perf_counter()
    all_episodes: list[dict[str, Any]] = []
    all_curves: list[dict[str, Any]] = []
    job_logs: list[dict[str, Any]] = []

    if shard_items:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
            futs = [
                pool.submit(_run_classical_job, j) if kind == "cl" else pool.submit(_run_rl_job, j)
                for kind, j in shard_items
            ]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                all_episodes.extend(res["episodes"])
                all_curves.extend(res["curves"])
                job_logs.append(
                    {
                        "job": res["job"],
                        "wall_s": res["wall_s"],
                        "raw_binary_viols": res.get("raw_binary_viols"),
                        "pid_counted_viols": res.get("pid_counted_viols"),
                    }
                )
                elapsed = time.perf_counter() - t_start
                print(
                    f"[{done:3d}/{len(shard_items)}] {res['job']:48s} {res['wall_s']:6.1f}s "
                    f"(elapsed {elapsed/60.0:5.1f}m)",
                    flush=True,
                )

    tag = args.shard_tag or (
        "preflight"
        if args.preflight
        else (f"{args.experiment}_shard{args.shard_index}of{args.num_shards}" if args.num_shards > 1 else args.experiment)
    )
    if all_episodes:
        ep_df = (
            pd.DataFrame(all_episodes)
            .sort_values(["experiment", "scenario", "split", "budget_tag", "controller", "seed", "episode_seed"])
            .reset_index(drop=True)
        )
        ep_df.to_csv(out_dir / f"episodes_{tag}.csv", index=False)
    if all_curves:
        c_df = (
            pd.DataFrame(all_curves)
            .sort_values(["experiment", "scenario", "controller", "seed", "env_steps"])
            .reset_index(drop=True)
        )
        c_df.to_csv(out_dir / f"curves_{tag}.csv", index=False)

    lp_summary: dict[str, Any] = {}
    if args.run_lp or (args.experiment in ("E3", "ALL") and args.shard_index == 0 and not args.preflight):
        for sp in splits:
            lp_summary[sp] = solve_flexbiogas_fixed_feed_lp(sp, SPLIT_SEED_MAP[sp])
        (out_dir / f"flexbiogas_lp_{tag}.json").write_text(json.dumps(lp_summary, indent=2))

    p09_rows: list[dict[str, Any]] = []
    if args.run_p09:
        p09_rows = run_two_endpoint_mass_balance_refinement((5, 10, 20))
        (out_dir / f"p09_conservation_{tag}.json").write_text(json.dumps(p09_rows, indent=2))

    meta = {
        "package_version": adm1_gym.__version__,
        "experiment": args.experiment,
        "preflight": bool(args.preflight),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "splits": list(splits),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "max_workers": max_workers,
        "n_jobs": len(shard_items),
        "total_wall_time_s": float(time.perf_counter() - t_start),
        "jobs": job_logs,
    }
    (out_dir / f"meta_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE {tag}: {len(shard_items)} jobs in {(time.perf_counter() - t_start)/60.0:.2f} min -> {out_dir}")


if __name__ == "__main__":
    main()
