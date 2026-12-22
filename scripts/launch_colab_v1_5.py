#!/usr/bin/env python3
"""Parallel Google Colab orchestrator for ADM1-Gym v1.5 (v0.2.0) benchmark shards.

Guarantees:
  - Uses isolated `--config` files per concurrent Colab session (no session-state race).
  - Always runs `colab stop` in a `finally:` block so zero idle VMs remain after success or error.
  - Downloads all shard CSV/JSON artifacts locally into `results_v1_5/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
from typing import Any


def pack_worktree(worktree_root: Path, tar_path: Path) -> Path:
    """Create a clean minimal tarball of `adm1_gym/`, `scripts/`, and `pyproject.toml`."""
    include_paths = [
        worktree_root / "pyproject.toml",
        worktree_root / "README.md",
        worktree_root / "adm1_gym",
        worktree_root / "scripts",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in include_paths:
            if not p.exists():
                continue
            if p.is_file():
                tf.add(p, arcname=p.relative_to(worktree_root))
            else:
                for child in sorted(p.rglob("*")):
                    if "__pycache__" in child.parts or child.suffix in (".pyc", ".pyo"):
                        continue
                    tf.add(child, arcname=child.relative_to(worktree_root))
    return tar_path


def _make_remote_driver_script(
    experiment: str,
    shard_index: int,
    num_shards: int,
    seeds: str,
    splits: str,
    run_lp: bool,
    run_p09: bool,
) -> str:
    extra_flags = []
    if run_lp:
        extra_flags.append("--run-lp")
    if run_p09:
        extra_flags.append("--run-p09")
    extra_str = json.dumps(extra_flags)
    return f"""
import os, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.perf_counter()
os.chdir("/content")
work = Path("/content/adm1_v15")
if work.exists():
    subprocess.run(["rm", "-rf", str(work)], check=True)
work.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/adm1_v15_src.tar.gz", "r:gz") as tf:
    tf.extractall(work)

print(f"[shard {shard_index}/{num_shards}] CPU count = {{os.cpu_count()}}", flush=True)

# Install only missing RL libraries (numpy/scipy/pandas/numba/torch/gymnasium are preinstalled on Colab)
deps = ["stable-baselines3>=2.3", "sb3-contrib>=2.3"]
pip_cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-input"] + deps
subprocess.run(pip_cmd, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(work)], check=True)

out_dir = Path("/content/shard_out")
out_dir.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["OMP_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"
env["NUMBA_NUM_THREADS"] = "1"
env["NUMBA_CACHE_DIR"] = "/content/numba_cache"
Path("/content/numba_cache").mkdir(parents=True, exist_ok=True)

n_workers = max(1, os.cpu_count() or 2)
cmd = [
    sys.executable,
    str(work / "scripts" / "run_benchmarks_v1_5.py"),
    "--experiment", {experiment!r},
    "--seeds", {seeds!r},
    "--splits", {splits!r},
    "--shard-index", "{shard_index}",
    "--num-shards", "{num_shards}",
    "--workers", str(n_workers),
    "--out-dir", str(out_dir),
] + {extra_str}

print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=str(work), env=env, check=True)

out_tar = Path("/content/shard_out.tar.gz")
with tarfile.open(out_tar, "w:gz") as tf:
    for f in sorted(out_dir.glob("*")):
        tf.add(f, arcname=f.name)

print(f"[shard {shard_index}/{num_shards}] COMPLETED in {{(time.perf_counter()-t0)/60.0:.2f}} min, archive={{out_tar.stat().st_size}} B", flush=True)
"""


def _run_cmd(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def run_one_colab_shard(
    shard_index: int,
    num_shards: int,
    src_tar: Path,
    results_dir: Path,
    experiment: str,
    seeds: str,
    splits: str,
    gpu: str | None,
    tpu: str | None,
    high_mem: bool,
    run_lp: bool,
    run_p09: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sess_name = f"adm1v15_{experiment.lower()}_s{shard_index}of{num_shards}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"colab_cfg_{sess_name}_"))
    cfg_path = tmp_dir / "sessions.json"
    driver_py = tmp_dir / "driver.py"
    driver_py.write_text(
        _make_remote_driver_script(
            experiment=experiment,
            shard_index=shard_index,
            num_shards=num_shards,
            seeds=seeds,
            splits=splits,
            run_lp=(run_lp and shard_index == 0),
            run_p09=(run_p09 and shard_index == 0),
        )
    )
    base = ["colab", "--config", str(cfg_path)]
    new_cmd = base + ["new", "-s", sess_name]
    if gpu:
        new_cmd += ["--gpu", gpu]
    elif tpu:
        new_cmd += ["--tpu", tpu]
    if high_mem and not tpu and gpu != "L4":
        new_cmd += ["--high-mem"]

    provisioned = False
    try:
        # Stagger simultaneous provisioning to avoid Colab /tun/m/assign burst throttling
        if shard_index > 0:
            time.sleep((shard_index % 4) * 5.0)
        r_new = None
        for attempt in range(3):
            r_new = _run_cmd(new_cmd, timeout=240)
            if r_new.returncode == 0:
                break
            time.sleep(15.0 * (attempt + 1))
        assert r_new is not None
        if r_new.returncode != 0:
            raise RuntimeError(f"colab new failed ({sess_name}): {r_new.stderr}\n{r_new.stdout}")
        provisioned = True
        print(f"[{sess_name}] Provisioned VM", flush=True)

        r_up = _run_cmd(base + ["upload", "-s", sess_name, str(src_tar), "/content/adm1_v15_src.tar.gz"], timeout=180)
        if r_up.returncode != 0:
            raise RuntimeError(f"colab upload failed ({sess_name}): {r_up.stderr}\n{r_up.stdout}")

        r_ex = _run_cmd(base + ["exec", "-s", sess_name, "--timeout", "0", "-f", str(driver_py)], timeout=14400)
        (results_dir / f"colab_log_{sess_name}.txt").write_text(
            f"=== STDOUT ===\n{r_ex.stdout}\n=== STDERR ===\n{r_ex.stderr}\n"
        )
        if r_ex.returncode != 0:
            raise RuntimeError(f"colab exec failed ({sess_name}): {r_ex.stderr[-1500:]}\n{r_ex.stdout[-1500:]}")

        local_tar = results_dir / f"out_{sess_name}.tar.gz"
        r_dl = _run_cmd(base + ["download", "-s", sess_name, "/content/shard_out.tar.gz", str(local_tar)], timeout=300)
        if r_dl.returncode != 0:
            raise RuntimeError(f"colab download failed ({sess_name}): {r_dl.stderr}\n{r_dl.stdout}")

        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(results_dir)
        local_tar.unlink(missing_ok=True)
        print(f"[{sess_name}] Downloaded & extracted in {(time.perf_counter()-t0)/60.0:.2f} min", flush=True)
        return {"session": sess_name, "shard_index": shard_index, "status": "ok", "wall_s": time.perf_counter() - t0}
    finally:
        if provisioned:
            r_st = _run_cmd(base + ["stop", "-s", sess_name], timeout=120)
            print(f"[{sess_name}] Stopped VM (rc={r_st.returncode})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate ADM1-Gym v1.5 shards across Google Colab VMs")
    parser.add_argument("--experiment", choices=["E1", "E2", "E3", "ALL"], required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--shard-indices", type=str, default="", help="Optional comma-separated subset of shards to run")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--splits", type=str, default="eval_id,eval_ood,eval_ood_v15_final")
    parser.add_argument("--gpu", type=str, default="")
    parser.add_argument("--tpu", type=str, default="")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--run-lp", action="store_true")
    parser.add_argument("--run-p09", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results_v1_5")
    args = parser.parse_args()

    worktree_root = Path(__file__).resolve().parents[1]
    results_dir = worktree_root / args.out_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    src_tar = Path(tempfile.mkdtemp(prefix="adm1_v15_pkg_")) / "adm1_v15_src.tar.gz"
    pack_worktree(worktree_root, src_tar)
    print(f"Packed source tarball: {src_tar} ({src_tar.stat().st_size:,} bytes)", flush=True)

    indices = (
        [int(x) for x in args.shard_indices.split(",") if x.strip()]
        if args.shard_indices
        else list(range(args.num_shards))
    )

    outcomes: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        futs = [
            pool.submit(
                run_one_colab_shard,
                shard_index=idx,
                num_shards=args.num_shards,
                src_tar=src_tar,
                results_dir=results_dir,
                experiment=args.experiment,
                seeds=args.seeds,
                splits=args.splits,
                gpu=args.gpu or None,
                tpu=args.tpu or None,
                high_mem=args.high_mem,
                run_lp=args.run_lp,
                run_p09=args.run_p09,
            )
            for idx in indices
        ]
        for fut in as_completed(futs):
            outcomes.append(fut.result())

    print(json.dumps(sorted(outcomes, key=lambda d: d["shard_index"]), indent=2))


if __name__ == "__main__":
    main()
