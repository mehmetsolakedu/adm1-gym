#!/usr/bin/env python3
"""Run full physical and numerical validation for ADM1-Gym and save CSV/JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from adm1_gym.evaluation import run_full_validation


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results"
    report = run_full_validation(out_dir)
    print(json.dumps(report, indent=2))
    print(f"\nSaved validation artifacts to {out_dir}")


if __name__ == "__main__":
    main()
