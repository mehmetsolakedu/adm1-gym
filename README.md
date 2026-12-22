# ADM1-Gym

**ADM1-Gym** (`v0.2.0`) is an open-source, Farama `Gymnasium`-compatible reinforcement learning (RL) and safe process-control benchmark suite built on a validated dynamic implementation of the IWA Anaerobic Digestion Model No. 1 (Rosen & Jeppsson, 2006 BSM2-ADM1 35-ODE formulation).

## Key Features

- **Validated, Accelerated BSM2-ADM1 Engine:** Full 35-state mesophilic ODE formulation matching the BSM2 steady-state benchmark across all 38 reported states (35 ODE states plus algebraic $S_{\mathrm{H}^+}$, $S_{\mathrm{co2}}$, and $S_{\mathrm{nh4}^+}$) to **$7.64 \times 10^{-7}$** maximum absolute deviation, with two-endpoint instantaneous stoichiometric COD, carbon, and nitrogen balance residuals below **$8.81 \times 10^{-16}$** (evaluated via `adm1_rhs_numpy` on SDIRK-integrated states). Bundles pure Python/SciPy reference backends (`scipy_radau`, `scipy_bdf`, `scipy_lsoda`) and a Numba-compiled L-stable Hairer–Wanner 5-stage `SDIRK4(3)` solver (`numba_sdirk4`) running **$8.91\times$ faster than SciPy `BDF`** with explicit `solver_failure_rate` accounting (**`0 / 6,333,672`** evaluated v0.2.0 transitions failed).
- **API-Enforced Controller Input Isolation (`v0.2.0`):** `BaseADM1Env.public_spec()` exports an immutable `PlantPublicSpec` dataclass (`act(obs, spec)` contract; realistic controllers raise `TypeError` on `Env` inputs), while `StrictObsOnlyWrapper` strips privileged physical keys (`oracle_state`, `pH`, `vfa_tot`, `s_nh3`, `methane_nm3_d`, `biogas_nm3_d`) from `info` dictionaries. Privileged `NMPC-Oracle` routes strictly through `act_privileged(obs, env)`.
- **4 Standardized Benchmark Scenarios (`SplitSpec` Registry):** Hierarchical `SeedSequence`-isolated `train` (`split_id=1`), `eval_id` (`split_id=2`, 10 episodes), archival `eval_ood` (`split_id=3`, 10 episodes), and dedicated held-out `eval_ood_v15_final` (`split_id=4`, 30 episodes):
  1. `ADM1-OLRShock-v0`: Acidic organic loading rate (OLR) surges and acidification arrest.
  2. `ADM1-FlexBiogas-v0`: Demand-driven flexible biogas CHP dispatch under 24 h electricity-price previews, gasholder SOC bounds, and an exact 240-step `HiGHS` fixed-feed LP reference.
  3. `ADM1-CoDigestionAmmonia-v0`: Two-stream N-rich vs. C-rich co-digestion ratio control balancing free-ammonia ($\mathrm{NH}_3$) inhibition and VFA souring.
  4. `ADM1-DelayedVFA-v0`: Partial observability with delayed laboratory VFA assays (24–48 h ID, 48–60 h OOD), supporting causal `FrameStackWrapper` and `RecurrentPPO` (LSTM) memory ablations.
- **Multi-Budget Benchmark & Safety Attribution:** Compares `PI`, yield-adaptive `MPC (P02)`, `PPO`, `SAC`, `PPO-Lag`, truncation-cost-decoupled `PPO-Lag-FixCost`, shielded `SAC-Shield` (+ unshielded `SAC-Shield-Raw`), `FrameStack` / `RecurrentPPO`, and $2 \times 2$ terminal-corrected `NMPC-Oracle (P03)` across 378 jobs, 10 RL seeds, and matched 48k / ~200k budgets using exact integer safety ($100\sum V_i \le 2\sum N_i$), Rockafellar–Uryasev expected shortfall ($\mathrm{ES}_{05}/\mathrm{ES}_{95}$), and two-way crossed-cluster bootstrap marginal 95% confidence intervals with Holm–Bonferroni-adjusted pairwise $p$-values.

## Installation

```bash
git clone https://github.com/mehmetsolakedu/adm1-gym.git
cd adm1-gym
pip install -e .            # Core ADM1 solver, Gymnasium environments, PI & MPC
pip install -e ".[rl]"      # Adds Stable-Baselines3, sb3-contrib, and PyTorch
pip install -e ".[rl,dev]"  # Adds pandas (needed by adm1_gym.evaluation), pytest, matplotlib, seaborn
```

## Quickstart

```python
import gymnasium as gym
import adm1_gym
from adm1_gym import SafetyShieldWrapper, StrictObsOnlyWrapper, EVAL_OOD_V15_FINAL_SEEDS

base_env = gym.make("ADM1-DelayedVFA-v0", split="eval_ood_v15_final").unwrapped
spec = base_env.public_spec()  # immutable PlantPublicSpec
env = StrictObsOnlyWrapper(SafetyShieldWrapper(base_env))
obs, info = env.reset(seed=EVAL_OOD_V15_FINAL_SEEDS[0])

for _ in range(240):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## Reproducing Validation, Benchmarks, and Summary Tables

```bash
pytest                                                                        # Run all 38 unit, isolation & Gymnasium check_env tests
python scripts/run_validation.py                                              # BSM2 steady-state, COD balance, solver speed & stress tests
python scripts/run_benchmarks_v1_5.py --experiment ALL --num-shards 8 --shard-index 0 --run-p09  # Shard 0 (+ auto LP replay & P09 conservation); repeat --shard-index 1..7
python scripts/analyze_results_v1_5.py                                        # Summary tables, ES05/ES95 & exact crossed-bootstrap inference
python scripts/build_ems_v1_5_assets.py                                       # LaTeX tables 3--9, printed Figs. 3/4/6/7 & strict-JSON verified facts
```

Archived v0.2.0 benchmark outputs reside in [`results_v1_5/`](results_v1_5/). Environment IDs (`-v0`), 35-ODE physics (`adm1_gym/model/`), and fixed evaluation seed ranges remain immutable across `v0.x` releases.

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@misc{solak2026adm1gym,
  author       = {Solak, Mehmet},
  title        = {{ADM1-Gym}: An Open-Source {Gymnasium} Benchmark Suite for Reinforcement Learning and Safe Process Control of Anaerobic Digestion},
  year         = {2026},
  version      = {0.2.0},
  url          = {https://github.com/mehmetsolakedu/adm1-gym}
}
```
