# ADM1-Gym

**ADM1-Gym** (`v0.3.1`) is an open-source, Farama `Gymnasium`-compatible stiff-ODE simulator and safe process-control environment suite built on the IWA Anaerobic Digestion Model No. 1 (Rosen & Jeppsson, 2006 BSM2-ADM1 35-ODE formulation).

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
- **Built-in Classical & Safe-RL Baselines (`adm1_gym.controllers`):** `PI`, online-adapted reduced-order `MPC` (with measured-pH anchoring in `v0.3.0`), privileged finite-horizon `NMPC-Oracle` (`act_privileged(obs, env)`), custom `PPO-Lag`, and `Stable-Baselines3` (`PPO`, `SAC`, `RecurrentPPO`) integrations.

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
python examples/softwarex_quickstart.py --no-plot
python examples/softwarex_quickstart.py --plot quickstart_olr_shock.png
python examples/softwarex_quickstart.py --no-plot --full-codig  # +30-seed CoDigestion check & COD/C/N balance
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
- Made `pandas`-dependent validation runners in `adm1_gym.evaluation` lazy so core `pip install -e .` installations run `examples/softwarex_quickstart.py --no-plot --full-codig` without `.[dev]`, backed by a dedicated core-only CI job.

### `v0.3.0`

- Added component-scaled vector `atol` support (`atol_mode="component"`, explicit 35-element `atol` arrays, and `default_component_atol()`) across `numba_sdirk4` and SciPy backends.
- Fixed unanchored surrogate pH prediction in `RealisticMPCController` on `CoDigestionAmmonia-v0` (`anchor_ph=True` by default, preserving `anchor_ph=False` for backward ablation).
- Added `examples/softwarex_quickstart.py` and GitHub Actions CI (`.github/workflows/ci.yml`).

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@misc{solak2026adm1gym,
  author       = {Solak, Mehmet},
  title        = {{ADM1-Gym}: A compiled stiff-ODE simulator and observation-isolated {Gymnasium} environment suite for anaerobic digestion control},
  year         = {2026},
  version      = {0.3.1},
  doi          = {10.5281/zenodo.25526396},
  url          = {https://github.com/mehmetsolakedu/adm1-gym}
}
```
