#!/usr/bin/env python3
"""Google Cloud Batch runner for ADM1-Gym v1.5 shards (auto-deleting VMs, zero idle cost).

Features:
  - Packs clean worktree tarball (`adm1_gym/`, `scripts/`, `pyproject.toml`) to GCS.
  - Installs CPU-only PyTorch (`download.pytorch.org/whl/cpu`) + Numba + SB3/sb3-contrib (~25s).
  - Runs `taskCount = len(shards)` parallel Cloud Batch tasks (`n2-highcpu-16` by default,
    auto-deleted by Batch on completion, hard cap `maxRunDuration=7200s`).
  - Full ALL/E3 runs automatically execute FlexBiogas LP on shard 0; pass `--run-p09` explicitly for P09 conservation.
  - Supports `--preflight` (1 tiny `n2-highcpu-4` task) to verify end-to-end Cloud Batch + GCS.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from launch_colab_v1_5 import pack_worktree


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit ADM1-Gym v1.5 shards to Google Cloud Batch")
    parser.add_argument("--experiment", choices=["E1", "E2", "E3", "ALL"], default="ALL")
    parser.add_argument("--preflight", action="store_true", help="Run 1 small preflight task on Cloud Batch")
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--shard-indices", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--splits", type=str, default="eval_id,eval_ood,eval_ood_v15_final")
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.environ.get("ADM1_GCS_BUCKET", "gs://your-gcs-bucket/adm1_v15"),
    )
    parser.add_argument("--region", type=str, default="europe-west1")
    parser.add_argument("--machine-type", type=str, default="n2-highcpu-16")
    parser.add_argument("--parallelism", type=int, default=2, help="Concurrent VMs (fits global 32-vCPU quota)")
    parser.add_argument("--provisioning", choices=["STANDARD", "SPOT"], default="STANDARD")
    parser.add_argument("--run-lp", action="store_true")
    parser.add_argument("--run-p09", action="store_true")
    parser.add_argument("--job-name", type=str, default="")
    args = parser.parse_args()

    worktree_root = Path(__file__).resolve().parents[1]
    if args.preflight:
        indices = [0]
        machine_type = "n2-highcpu-4"
        cpu_milli = 3500
        mem_mib = 3072
        workers_per_vm = 4
        max_dur = "1200s"
        run_id = args.job_name or f"adm1-v15-pf-{int(time.time())}"
    else:
        indices = [int(x) for x in args.shard_indices.split(",") if x.strip()]
        machine_type = args.machine_type
        vcpus = int(machine_type.rsplit("-", 1)[-1]) if machine_type.rsplit("-", 1)[-1].isdigit() else 16
        cpu_milli = max(2000, (vcpus - 2) * 1000)
        mem_mib = max(4096, (vcpus - 4) * 1024)
        workers_per_vm = max(1, vcpus - 2)
        max_dur = "7200s"
        run_id = args.job_name or f"adm1-v15-{args.experiment.lower()}-{int(time.time())}"

    gcs_prefix = f"{args.bucket.rstrip('/')}/{run_id}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="adm1_batch_"))
    src_tar = tmp_dir / "adm1_v15_src.tar.gz"
    pack_worktree(worktree_root, src_tar)
    print(f"Uploading {src_tar.stat().st_size:,} B source tarball to {gcs_prefix}/adm1_v15_src.tar.gz", flush=True)
    subprocess.run(["gcloud", "storage", "cp", str(src_tar), f"{gcs_prefix}/adm1_v15_src.tar.gz"], check=True)

    idx_map_str = " ".join(str(i) for i in indices)
    lp_flag = "--run-lp" if args.run_lp else ""
    p09_flag = "--run-p09" if args.run_p09 else ""

    if args.preflight:
        run_block = """
python3 "$WORK/scripts/run_benchmarks_v1_5.py" --preflight --workers "$(nproc)" --out-dir "$OUT"
"""
    else:
        run_block = f"""
EXTRA_FLAGS=""
if [ "$SHARD_IDX" = "0" ]; then
  EXTRA_FLAGS="{lp_flag} {p09_flag}"
fi
python3 "$WORK/scripts/run_benchmarks_v1_5.py" \\
  --experiment {args.experiment} \\
  --seeds "{args.seeds}" \\
  --splits "{args.splits}" \\
  --shard-index "$SHARD_IDX" \\
  --num-shards {args.num_shards} \\
  --workers {workers_per_vm} \\
  --out-dir "$OUT" \\
  $EXTRA_FLAGS
"""

    script = f"""set -euo pipefail
SHARDS=({idx_map_str})
SHARD_IDX="${{SHARDS[$BATCH_TASK_INDEX]}}"
echo "[CloudBatch] task=$BATCH_TASK_INDEX -> shard=$SHARD_IDX/{args.num_shards}, CPUs=$(nproc)"
apt-get update -qq && apt-get install -y -qq --no-install-recommends python3-pip >/dev/null
WORK="/tmp/adm1_v15"
OUT="/tmp/shard_out_${{SHARD_IDX}}"
mkdir -p "$WORK" "$OUT" /tmp/numba_cache
gcloud storage cp "{gcs_prefix}/adm1_v15_src.tar.gz" /tmp/adm1_v15_src.tar.gz
tar -xzf /tmp/adm1_v15_src.tar.gz -C "$WORK"
python3 -m pip install -q --no-input --break-system-packages --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install -q --no-input --break-system-packages numpy scipy pandas numba gymnasium stable-baselines3 sb3-contrib
python3 -m pip install -q --no-deps --break-system-packages -e "$WORK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/numba_cache
{run_block}
tar -czf "/tmp/out_shard_${{SHARD_IDX}}.tar.gz" -C "$OUT" .
gcloud storage cp "/tmp/out_shard_${{SHARD_IDX}}.tar.gz" "{gcs_prefix}/out_shard_${{SHARD_IDX}}.tar.gz"
echo "[CloudBatch] shard=$SHARD_IDX uploaded to {gcs_prefix}/out_shard_${{SHARD_IDX}}.tar.gz"
"""

    batch_cfg = {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": "gcr.io/google.com/cloudsdktool/google-cloud-cli:slim",
                                "entrypoint": "/bin/bash",
                                "commands": ["-c", script],
                            }
                        }
                    ],
                    "computeResource": {"cpuMilli": cpu_milli, "memoryMib": mem_mib},
                    "maxRunDuration": max_dur,
                    "maxRetryCount": 1 if args.preflight else 2,
                },
                "taskCount": len(indices),
                "parallelism": min(len(indices), max(1, int(args.parallelism))),
            }
        ],
        "allocationPolicy": {
            "instances": [
                {
                    "policy": {
                        "machineType": machine_type,
                        "provisioningModel": args.provisioning,
                    }
                }
            ]
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }
    cfg_path = tmp_dir / "batch_job.json"
    cfg_path.write_text(json.dumps(batch_cfg, indent=2))
    print(
        f"Submitting Cloud Batch job {run_id} ({len(indices)} tasks x {machine_type} [{args.provisioning}], gcs={gcs_prefix})",
        flush=True,
    )
    subprocess.run(
        [
            "gcloud", "batch", "jobs", "submit", run_id,
            "--location", args.region,
            "--config", str(cfg_path),
        ],
        check=True,
    )
    meta_out = {
        "job_name": run_id,
        "region": args.region,
        "gcs_prefix": gcs_prefix,
        "shards": indices,
        "machine_type": machine_type,
        "provisioning": args.provisioning,
        "preflight": bool(args.preflight),
    }
    meta_file = worktree_root / "results_v1_5" / f"cloud_batch_{run_id}.json"
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta_out, indent=2))
    print(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    main()
