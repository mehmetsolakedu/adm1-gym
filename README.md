# ADM1-Gym

**ADM1-Gym** (`v0.3.1`) is an open-source, Farama `Gymnasium`-compatible stiff-ODE simulator and safe process-control benchmark suite built on the IWA Anaerobic Digestion Model No. 1 (Rosén & Jeppsson, 2006 BSM2-ADM1 35-ODE formulation).

- **Live In-Browser 35-ODE Simulator (ADM1-Gym Studio):** <https://mehmetsolak.cc/adm1-gym/>
- **Documentation & Overview:** <https://mehmetsolak.cc/projeler/adm1-gym.html>
- **Source & Releases:** <https://github.com/mehmetsolakedu/adm1-gym>
- **Zenodo Concept Archive (all versions):** <https://doi.org/10.5281/zenodo.25526396>

## Key Features

- **Compiled Stiff-ODE Engine (`adm1_gym.model`):** Full 35-state mesophilic BSM2-ADM1 ODE system matching all 38 published BSM2 steady-state targets (35 ODE states plus algebraic $S_{\mathrm{H}^+}$, $S_{\mathrm{co2}}$, and $S_{\mathrm{nh4}^+}$) to $7.64 \times 10^{-7}$ max absolute deviation and two-endpoint instantaneous stoichiometric COD, C, and N conservation residuals $< 10^{-15}$. Includes a Numba-compiled 5-stage Hairer–Wanner L-stable `SDIRK4(3)` solver (`numba_sdirk4`) alongside SciPy `BDF`, `Radau`, and `LSODA` backends, explicit solver failure accounting (`total_failures`, `failure_rate`), and component-scaled vector absolute tolerances (`atol_mode="component"` / `default_component_atol`) to prevent coarse-tolerance excursions across the dissolved-hydrogen Monod pole ($K_{S,\mathrm{h2}} = 7 \times 10^{-6}\,\mathrm{kg\,COD/m}^3$).
- **API-Enforced Observation Isolation (`adm1_gym.envs`):** `BaseADM1Env.public_spec()` exports an immutable `PlantPublicSpec` dataclass (`act(obs, spec)` contract; realistic controllers raise `TypeError` if passed an `Env`), while `StrictObsOnlyWrapper` strips privileged physical state keys from `info` dictionaries. `SafetyShieldWrapper` separates raw policy actions from executed shielded actions for transparent attribution.
- **Four Standardized Gymnasium Control Scenarios (`SplitSpec` Registry):** Deterministic `SeedSequence`-isolated `train`, `eval_id`, `eval_ood`, and `eval_ood_v15_final` splits:
  1. `ADM1-OLRShock-v0`: Acidic organic loading rate (OLR) surges and acidification control.
  2. `ADM1-FlexBiogas-v0`: Demand-driven flexible biogas CHP dispatch under 24 h electricity-price previews and gasholder state-of-charge bounds.
  3. `ADM1-CoDigestionAmmonia-v0`: Two-stream N-rich vs. C-rich co-digestion ratio control balancing free-ammonia ($\mathrm{NH}_3$) inhibition and VFA souring.
  4. `ADM1-DelayedVFA-v0`: Partial observability with sparse, delayed laboratory VFA assays and `FrameStackWrapper` support.
- **Built-in Classical & Safe-RL Baselines (`adm1_gym.controllers`):** `PI`, online-adapted reduced-order `MPC` (with measured-pH anchoring in `v0.3.0+`), privileged finite-horizon `NMPC-Oracle` (`act_privileged(obs, env)`), `HiGHS` linear-programming ceiling, custom `PPO-Lag`, and `Stable-Baselines3` (`PPO`, `SAC`, `RecurrentPPO`) integrations.

## Verification, Three-Scale Validation & Benchmark Summary

- **Stiff-ODE verification & work–precision:** Fourth-order slow-state convergence ($p = 3.96\text{--}4.01$) alongside Prothero–Robinson fast-state order reduction; component-scaled vector `atol` prevents silent $3 \times 10^8$ coarse-tolerance divergence in SciPy `BDF`/`Radau`/`LSODA`; fused LLVM `SDIRK4(3)` runs **$8.65\times$ faster** than Numba-RHS `BDF` (`x86_64`) and **$1.73\times$ faster** with **$6.6\times$ lower error** than compiled Numba-RHS `LSODA` (`arm64`) at $\mathrm{rtol} = 10^{-6}$.
- **Three-scale open-loop validation (`14,556` fault-free substeps, `0` solver failures):**
  - **Municipal (`3,672 m³`, Muscatine WRRF):** Calibration trims 567-day pH/alkalinity MAE by `55%`/`70%` and raises early 202-day biogas $R^2$ to `0.486`, while mapping post-April 2022 feedstock drift where zero-shot BSM2 retains higher full-horizon biogas $R^2$ (`0.152` vs. `0.017`).
  - **Laboratory (`1 L`, INRAE microalgae CSTR):** Control NRMSE `0.7%–10.7%` (pH MAE `0.038`), exposing standard BSM2's omission of the measured `29.1 g COD/L` VFA overload collapse.
  - **Pilot (`72 L`, Sempre-Bio agro-residue, `doi:10.1016/j.wmb.2025.100201`):** Buffer-anchored calibration stabilizes `40/40` bootstraps (`pH 7.26–7.42`), improves $\mathrm{CH}_4\%$ MAE (`2.22` vs. `2.95 pp`) and GC-VFA accuracy (`-93%–96%` MAE), and diagnoses gas-only alkalinity drain and pooled-split Simpson bias.
- **Four-task `OOD-30` controller benchmark (`378` jobs, `32,600` episodes, `0` solver failures):** `PI` (`91.1` / `87.8 kEUR`) and `MPC` (`81.5` / `86.1 kEUR`) lead `OLRShock-v0` and `FlexBiogas-v0` (fixed-feed `HiGHS` LP ceiling `92.5 kEUR`, `0.00%` viol); unshielded constrained RL (`PPO-Lag*`, `167.3 kEUR`, `0.86%` viol) beats ID-tuned `PI` (`+46.3%`) and pH-anchored `MPC` (`+24.6%`, `134.2 kEUR`, `0.00%` viol) on `CoDigestionAmmonia-v0`; on `DelayedVFA-v0`, `Shield-Only (Nom.)` achieves `0.00%` violations (`59.2 kEUR`), while raw-actor rollouts expose `36%–77%` hidden shock crashes under naive shielding.

## Installation

```bash
git clone https://github.com/mehmetsolakedu/adm1-gym.git
cd adm1-gym
pip install -e .            # Core ADM1 solver, Gymnasium environments, PI & MPC
pip install -e ".[rl]"      # Adds Stable-Baselines3, sb3-contrib, and PyTorch
pip install -e ".[rl,dev]"  # Adds pytest, pandas, matplotlib, and seaborn
```

## Quickstart

Run the self-contained quickstart verification and figure demo (requires `pip install -e ".[dev]"` for `--plot`):

```bash
python -m examples.quickstart --no-plot
python -m examples.quickstart --plot quickstart_olr_shock.png
python -m examples.quickstart --no-plot --full-codig  # +30-seed CoDigestion check & COD/C/N balance
```

Minimal Python API example:

```python
import gymnasium as gym
import adm1_gym
from adm1_gym import EVAL_OOD_V15_FINAL_SEEDS, SafetyShieldWrapper, StrictObsOnlyWrapper
from adm1_gym.controllers import RealisticMPCController

raw_env = gym.make("ADM1-OLRShock-v0", split="eval_ood_v15_final").unwrapped
spec = raw_env.public_spec()  # immutable PlantPublicSpec
env = StrictObsOnlyWrapper(SafetyShieldWrapper(raw_env))
ctrl = RealisticMPCController("OLRShock-v0")

obs, info = env.reset(seed=EVAL_OOD_V15_FINAL_SEEDS[0])
ctrl.reset()
for _ in range(240):
    action = ctrl.act(obs, spec)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## Running Tests

```bash
pytest
```

## Changelog

### `v0.3.1`

- Forwarded `atol_mode` and vector `atol` through `BaseADM1Env` / `gym.make(..., atol_mode="component")`.
- Added explicit fail-fast rejection of negative/non-finite `dt`, boolean tolerance/step arguments, and non-finite policy actions in `ADM1Solver`, `BaseADM1Env`, and `SafetyShieldWrapper`.
- Made `pandas`-dependent validation runners in `adm1_gym.evaluation` lazy so core `pip install -e .` installations run `python -m examples.quickstart --no-plot --full-codig` without `.[dev]`, backed by a dedicated core-only CI job.

### `v0.3.0`

- Added component-scaled vector `atol` support (`atol_mode="component"`, explicit 35-element `atol` arrays, and `default_component_atol()`) across `numba_sdirk4` and SciPy backends.
- Fixed unanchored surrogate pH prediction in `RealisticMPCController` on `CoDigestionAmmonia-v0` (`anchor_ph=True` by default, preserving `anchor_ph=False` for backward ablation).
- Added quickstart demo (`examples/quickstart.py`) and GitHub Actions CI (`.github/workflows/ci.yml`).

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@misc{solak2026adm1gym,
  author       = {Solak, Mehmet},
  title        = {{ADM1-Gym}: A compiled stiff-ODE simulator and safe reinforcement learning benchmark for anaerobic digestion},
  year         = {2026},
  version      = {0.3.1},
  doi          = {10.5281/zenodo.25526396},
  url          = {https://github.com/mehmetsolakedu/adm1-gym}
}
```
