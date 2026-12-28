"""Base Gymnasium environment for ADM1-Gym anaerobic digestion control benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from adm1_gym.model import (
    ADM1Params,
    ADM1Solver,
    AtolMode,
    BackendName,
    BSM2_INFLUENT,
    BSM2_INITIAL_STATE,
    BSM2_Q_IN,
    DEFAULT_PARAMS,
    compute_observables,
)
from adm1_gym.envs.disturbances import (
    EpisodeDisturbances,
    SPLIT_IDS,
    SPLIT_SPECS,
    SplitName,
    generate_disturbances,
    make_isolated_rng,
)
from adm1_gym.envs.public_spec import PlantPublicSpec

# Physical energy conversion constants
CH4_LHV_KWH_PER_NM3: float = 9.97   # Lower heating value of CH4 [kWh/Nm3]
CHP_ELEC_EFF: float = 0.38          # Electrical conversion efficiency of biogas CHP [-]
CH4_KWH_ELEC_PER_NM3: float = CH4_LHV_KWH_PER_NM3 * CHP_ELEC_EFF  # ~3.7886 kWh_e / Nm3 CH4

# Cached exact BSM2 steady-state initial condition (computed once lazily)
_CACHED_BSM2_SS: np.ndarray | None = None


def get_bsm2_steady_state(params: ADM1Params = DEFAULT_PARAMS) -> np.ndarray:
    """Return exact BSM2-ADM1 steady-state vector (cached for default parameters)."""
    global _CACHED_BSM2_SS
    if params == DEFAULT_PARAMS and _CACHED_BSM2_SS is not None:
        return _CACHED_BSM2_SS.copy()
    solver = ADM1Solver(params=params, backend="numba_sdirk4", rtol=1e-8, atol=1e-10, max_steps=10000)
    res = solver.step(BSM2_INITIAL_STATE.copy(), 200.0, BSM2_Q_IN, BSM2_INFLUENT)
    if not res.success:
        raise RuntimeError(f"Failed to compute BSM2 steady state: {res.error_msg}")
    if params == DEFAULT_PARAMS:
        _CACHED_BSM2_SS = res.state.copy()
    return res.state.copy()


class BaseADM1Env(gym.Env, ABC):
    """Abstract base Gymnasium environment for BSM2-ADM1 control scenarios.

    Design invariants:
      1. External action space is normalized Box(-1, 1, shape=(2,), float32).
      2. Physical box bounds and per-step ramp-rate limits are enforced inside the plant.
      3. Observations contain ONLY realistic noisy plant measurements (never hidden states or future shocks).
      4. Safety constraint violations and stiff-ODE failures are always explicitly reported in `info`.
    """

    metadata = {"render_modes": []}

    scenario_name: str = "BaseADM1"
    obs_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()

    def __init__(
        self,
        split: SplitName = "train",
        dt: float = 0.25,
        episode_days: float = 60.0,
        backend: BackendName = "numba_sdirk4",
        rtol: float = 1.0e-6,
        atol: float | Sequence[float] | np.ndarray | None = None,
        params: ADM1Params = DEFAULT_PARAMS,
        enable_noise: bool = True,
        reward_safety_weight: float = 1.0,
        atol_mode: AtolMode = "scalar",
    ) -> None:
        super().__init__()
        if split not in SPLIT_SPECS:
            raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_SPECS)}")
        self.split: SplitName = split
        self.dt: float = float(dt)
        self.episode_days: float = float(episode_days)
        self.n_steps: int = int(round(self.episode_days / self.dt))
        self.params = params
        self.enable_noise = bool(enable_noise)
        self.reward_safety_weight = float(reward_safety_weight)

        self.solver = ADM1Solver(
            params=params,
            backend=backend,
            rtol=rtol,
            atol=atol,
            atol_mode=atol_mode,
        )

        # Subclass defines physical bounds and max ramps
        self.u_low: np.ndarray
        self.u_high: np.ndarray
        self.u_init: np.ndarray
        self.u_max_ramp: np.ndarray

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space: spaces.Box

        # Episode state
        self._state: np.ndarray = np.zeros(35, dtype=np.float64)
        self._obs_phys: dict[str, float] = {}
        self._u_prev: np.ndarray = np.zeros(2, dtype=np.float64)
        self._step_idx: int = 0
        self._disturbances: EpisodeDisturbances | None = None
        self._episode_seed: int = 0
        self._noise_rng: np.random.Generator = np.random.default_rng(0)
        self._solver_failed_count: int = 0

    # --- Action scaling & ramp limiting ---

    def public_spec(self) -> PlantPublicSpec:
        """Return an immutable PlantPublicSpec containing zero privileged plant state."""
        return PlantPublicSpec.from_env(self)

    def action_to_physical(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return self.u_low + 0.5 * (a + 1.0) * (self.u_high - self.u_low)

    def physical_to_action(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        a = 2.0 * (u_arr - self.u_low) / np.maximum(self.u_high - self.u_low, 1.0e-12) - 1.0
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def apply_ramp_limit(self, u_target: np.ndarray) -> tuple[np.ndarray, bool]:
        u_clipped_box = np.clip(u_target, self.u_low, self.u_high)
        delta = u_clipped_box - self._u_prev
        delta_clamped = np.clip(delta, -self.u_max_ramp, self.u_max_ramp)
        u_exec = np.clip(self._u_prev + delta_clamped, self.u_low, self.u_high)
        ramp_clipped = bool(np.any(np.abs(u_exec - u_clipped_box) > 1.0e-9))
        return u_exec, ramp_clipped

    # --- Subclass hooks ---

    def _reset_scenario_state(self) -> None:
        """Hook for scenario-specific internal state (e.g., gasholder SOC, VFA delay queue)."""

    @abstractmethod
    def _build_influent_and_flow(self, u_exec: np.ndarray, step_idx: int) -> tuple[float, np.ndarray]:
        """Map executed physical action u_exec and disturbance at step_idx to (q_in, influent[26])."""

    @abstractmethod
    def _post_step_update(self, u_exec: np.ndarray, obs_phys: dict[str, float], step_idx: int) -> dict[str, float]:
        """Update scenario-specific auxiliary states (e.g., gasholder, VFA buffer) and return extra scalars."""

    @abstractmethod
    def _evaluate_step(
        self,
        u_exec: np.ndarray,
        obs_phys: dict[str, float],
        extra: dict[str, float],
        step_idx: int,
    ) -> tuple[float, dict[str, Any]]:
        """Compute step (reward, kpi_and_safety_dict)."""

    @abstractmethod
    def _build_observation(self, obs_phys: dict[str, float], step_idx: int) -> np.ndarray:
        """Build realistic noisy observation vector (float32)."""

    # --- Gymnasium API ---

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._episode_seed = int(seed)
        else:
            self._episode_seed = int(self.np_random.integers(0, 2**31 - 1))

        # Dedicated collision-free sensor noise RNG isolated by (split, scenario, episode_seed)
        self._noise_rng = make_isolated_rng(self.split, self.scenario_name, self._episode_seed, stream_id=2)
        self._disturbances = generate_disturbances(
            scenario=self.scenario_name,
            n_steps=self.n_steps,
            dt=self.dt,
            split=self.split,
            seed=self._episode_seed,
        )

        # Initialize from exact BSM2 steady state.
        # In train split, perturb ONLY slow particulate pools (indices 12..23: X_xc..X_I) by +-3%
        # to preserve exact charge balance (S_IN/S_IC/VFAs/ions) and headspace gas pressure at t=0.
        self._state = get_bsm2_steady_state(self.params)
        if self.split == "train":
            perturb = np.ones(35, dtype=np.float64)
            perturb[12:24] = self._noise_rng.uniform(0.97, 1.03, size=12)
            self._state = self._state * perturb

        self._u_prev = self.u_init.copy()
        self._step_idx = 0
        self._solver_failed_count = 0
        self._obs_phys = compute_observables(self._state, self.params)
        self._reset_scenario_state()

        obs = self._build_observation(self._obs_phys, 0)
        info: dict[str, Any] = {
            "step": 0,
            "split": self.split,
            "episode_seed": self._episode_seed,
            "pH": self._obs_phys["pH"],
            "vfa_tot": self._obs_phys["vfa_tot"],
            "s_nh3": self._obs_phys["S_nh3"],
            "methane_nm3_d": self._obs_phys["q_ch4_stp"],
            "biogas_nm3_d": self._obs_phys["q_gas_stp"],
            "oracle_state": self._state.copy(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._disturbances is not None, "Call reset() before step()"
        raw_in = np.asarray(action, dtype=np.float64)
        if raw_in.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {raw_in.shape}")
        if not np.all(np.isfinite(raw_in)):
            self._solver_failed_count += 1
            rem_steps = max(1, self.n_steps - self._step_idx)
            fail_reward = -max(100.0, 6.0 * rem_steps)
            obs = self._build_observation(self._obs_phys, self._step_idx)
            info: dict[str, Any] = {
                "step": self._step_idx + 1,
                "solver_failed": True,
                "crashed_solver": True,
                "crashed_souring": False,
                "solver_error_code": -13,
                "solver_error_msg": "Non-finite action",
                "solver_nfev": 0,
                "raw_action": raw_in.astype(np.float32),
                "executed_action": self.physical_to_action(self._u_prev),
                "u_exec": self._u_prev.copy(),
                "ramp_clipped": False,
                "shield_intervened": False,
                "constraint_violation": True,
                "violation_magnitude": 10.0,
                "cost": 1.0,
                "raw_reward": float(fail_reward),
                "violation_details": {"solver_failed": True, "non_finite_action": True},
                "pH": float("nan"),
                "vfa_tot": float("nan"),
                "s_nh3": float("nan"),
                "methane_nm3_d": 0.0,
                "biogas_nm3_d": 0.0,
                "revenue_eur": 0.0,
                "opex_eur": 0.0,
                "net_profit_eur": 0.0,
                "oracle_state": self._state.copy(),
            }
            return obs, float(fail_reward), True, False, info

        raw_action = np.clip(raw_in, -1.0, 1.0)
        u_target = self.action_to_physical(raw_action)
        u_exec, ramp_clipped = self.apply_ramp_limit(u_target)

        q_in, influent = self._build_influent_and_flow(u_exec, self._step_idx)
        res = self.solver.step(self._state, self.dt, q_in, influent)

        if not res.success:
            self._solver_failed_count += 1
            # Never mask stiff-ODE failure: explicitly terminate and scale penalty by remaining horizon
            rem_steps = max(1, self.n_steps - self._step_idx)
            fail_reward = -max(100.0, 6.0 * rem_steps)
            obs = self._build_observation(self._obs_phys, self._step_idx)
            info: dict[str, Any] = {
                "step": self._step_idx + 1,
                "solver_failed": True,
                "crashed_solver": True,
                "crashed_souring": False,
                "solver_error_code": res.error_code,
                "solver_error_msg": res.error_msg,
                "solver_nfev": res.nfev,
                "raw_action": raw_action.astype(np.float32),
                "executed_action": self.physical_to_action(u_exec),
                "u_exec": u_exec.copy(),
                "ramp_clipped": ramp_clipped,
                "shield_intervened": False,
                "constraint_violation": True,
                "violation_magnitude": 10.0,
                "cost": 1.0,
                "raw_reward": float(fail_reward),
                "violation_details": {"solver_failed": True},
                "pH": float("nan"),
                "vfa_tot": float("nan"),
                "s_nh3": float("nan"),
                "methane_nm3_d": 0.0,
                "biogas_nm3_d": 0.0,
                "revenue_eur": 0.0,
                "opex_eur": 0.0,
                "net_profit_eur": 0.0,
                "oracle_state": self._state.copy(),
            }
            return obs, float(fail_reward), True, False, info

        self._state = res.state
        self._u_prev = u_exec.copy()
        self._obs_phys = compute_observables(self._state, self.params)
        extra = self._post_step_update(u_exec, self._obs_phys, self._step_idx)
        reward, eval_info = self._evaluate_step(u_exec, self._obs_phys, extra, self._step_idx)

        self._step_idx += 1
        truncated = self._step_idx >= self.n_steps
        # Terminate early only on catastrophic unrecoverable souring (pH < 4.5);
        # scale crash penalty by remaining steps to eliminate early-termination reward hacking.
        terminated = bool(self._obs_phys["pH"] < 4.5)
        if terminated:
            rem_steps = max(1, self.n_steps - self._step_idx)
            reward -= max(50.0, 5.0 * rem_steps)

        obs = self._build_observation(self._obs_phys, self._step_idx)
        info = {
            "step": self._step_idx,
            "solver_failed": False,
            "crashed_solver": False,
            "crashed_souring": bool(terminated),
            "solver_error_code": 0,
            "solver_error_msg": "",
            "solver_nfev": res.nfev,
            "raw_action": raw_action.astype(np.float32),
            "executed_action": self.physical_to_action(u_exec),
            "u_exec": u_exec.copy(),
            "ramp_clipped": ramp_clipped,
            "shield_intervened": False,
            "raw_reward": float(reward),
            "pH": self._obs_phys["pH"],
            "vfa_tot": self._obs_phys["vfa_tot"],
            "s_nh3": self._obs_phys["S_nh3"],
            "methane_nm3_d": self._obs_phys["q_ch4_stp"],
            "biogas_nm3_d": self._obs_phys["q_gas_stp"],
            "oracle_state": self._state.copy(),
            **eval_info,
        }
        return obs, float(reward), terminated, truncated, info
