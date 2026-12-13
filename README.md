# ADM1-Gym

**ADM1-Gym** (`v0.1.0`) is an open-source, Farama `Gymnasium`-compatible reinforcement learning (RL) and safe process-control benchmark suite built on a validated dynamic implementation of the IWA Anaerobic Digestion Model No. 1 (Rosen & Jeppsson, 2006 BSM2-ADM1 35-ODE formulation).

## Key Features

- **Validated, Accelerated BSM2-ADM1 Engine:** Full 35-state mesophilic ODE formulation matching the 14-digit BSM2 steady-state benchmark across all 38 reported states (35 ODE states plus algebraic $S_{\mathrm{H}^+}$, $S_{\mathrm{co2}}$, and $S_{\mathrm{nh4}^+}$) to **$7.64 \times 10^{-7}$** maximum absolute deviation ($26\times$ tighter than `PyADM1`) and instantaneous RHS COD balance to **$5.80 \times 10^{-16}$**. Bundles both pure Python/SciPy reference backends (`scipy_radau`, `scipy_bdf`, `scipy_lsoda`) and a Numba-compiled L-stable Hairer–Wanner 5-stage `SDIRK4(3)` solver (`numba_sdirk4`) running **$8.91\times$ faster than SciPy `BDF`** ($9.91\times$ faster than `scipy_radau`, $57.2\times$ faster than gold `Radau` at $\mathrm{rtol}=10^{-10}$) with explicit `solver_failure_rate` accounting (**`0 / 585,575`** evaluated transitions failed).
- **4 Standardized Benchmark Scenarios** (hierarchical `SeedSequence`-isolated `train`, in-distribution `eval_id`, and held-out out-of-distribution `eval_ood` splits; 60-day episodes, 6-hour steps, actuator ramp limits, noisy sensors):
  1. `ADM1-OLRShock-v0`: High-strength acidic organic loading rate (OLR) surges and acidification arrest.
  2. `ADM1-FlexBiogas-v0`: Demand-driven flexible biogas CHP dispatch under dynamic day-ahead electricity prices and finite gasholder bounds (with terminal inventory settlement).
  3. `ADM1-CoDigestionAmmonia-v0`: Two-stream N-rich vs. C-rich co-digestion ratio control balancing free-ammonia ($\mathrm{NH}_3$) inhibition and VFA souring.
  4. `ADM1-DelayedVFA-v0`: Partial observability with noisy online gas/pH trends and sparse laboratory VFA assays delayed by 24–48 h in ID and 48–60 h with $1.5\times$ noise in OOD.
- **Matched Controller & Safety-Shield Attribution Suite:** Compares supervisory anti-windup `PI`, matched-observation reduced-order `MPC`, `PPO`, `SAC`, `TD3`, CMDP PID-Lagrangian `PPO-Lag`, observation-shielded `SAC-Shield` (with separate `a_raw` vs. `a_exec` logging and unshielded `SAC-Shield-Raw` ablation), and an isolated finite-horizon `NMPC-Oracle` upper bound across 5 seeds.

## Installation

```bash
git clone https://github.com/mehmetsolakedu/adm1-gym.git
cd adm1-gym
pip install -e .            # Core ADM1 solver, Gymnasium environments, PI & MPC
pip install -e ".[rl]"      # Adds Stable-Baselines3 and PyTorch for RL & Safe-RL
pip install -e ".[rl,dev]"  # Adds pytest, matplotlib, seaborn, pandas
```

## Quickstart

```python
import gymnasium as gym
import adm1_gym
from adm1_gym import SafetyShieldWrapper, EVAL_OOD_SEEDS

base_env = gym.make("ADM1-DelayedVFA-v0", split="eval_ood").unwrapped
env = SafetyShieldWrapper(base_env)
obs, info = env.reset(seed=EVAL_OOD_SEEDS[0])

for _ in range(240):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## Reproducing Validation, Benchmarks, and Summary Tables

```bash
pytest                               # Run all 27 unit & Gymnasium check_env tests
python scripts/run_validation.py     # BSM2 steady-state, COD balance, solver speed & stress tests
python scripts/run_benchmarks.py     # Full 4 scenarios x 8 controllers x 5 seeds (112 jobs, ID + OOD)
python scripts/analyze_results.py    # Statistical summary tables (results/benchmark_summary.csv)
python scripts/generate_figures.py   # Reference figure generation scripts
```

All published benchmark outputs (including per-episode metrics, nonparametric cross-seed medians/IQRs, learning curves, trajectories, and solver validation tables) are archived in [`results/`](results/). Environment IDs (`-v0`) and fixed `eval_id`/`eval_ood` seed ranges remain immutable across `v0.x` releases.

## Documentation

- [`SPEC.md`](SPEC.md): Formal benchmark specification, state/action spaces, and disturbance splits.
- [`DECISIONS.md`](DECISIONS.md): Engineering and modeling decision log.
- [`results/analysis_report.md`](results/analysis_report.md): Complete summary of all 112 multi-seed benchmark evaluations.

## License & Citation

Released under the [MIT License](LICENSE).

If you use `ADM1-Gym` in academic work, please cite:

```bibtex
@misc{solak2026adm1gym,
  author       = {Solak, Mehmet},
  title        = {{ADM1-Gym}: An Open-Source {Gymnasium} Benchmark Suite for Reinforcement Learning and Safe Process Control of Anaerobic Digestion},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/mehmetsolakedu/adm1-gym}
}
```
