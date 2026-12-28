"""Unified ADM1 ODE solver interface supporting SciPy and Numba-SDIRK4 backends.

Explicitly tracks numerical failures (`NaN`, `Inf`, non-convergence, step underflow,
or timeout) without silent clamping or masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence
import time
import numpy as np
from scipy.integrate import solve_ivp

from adm1_gym.model.params import (
    ADM1Params,
    BSM2_INITIAL_STATE,
    DEFAULT_PARAMS,
    N_INFLUENT,
    N_STATES,
)
from adm1_gym.model.adm1_ode import adm1_rhs_numpy
from adm1_gym.model.fast_ode import integrate_sdirk4_vec


BackendName = Literal["numba_sdirk4", "scipy_bdf", "scipy_radau", "scipy_lsoda"]
AtolMode = Literal["scalar", "component"]


def default_component_atol(
    rtol: float = 1.0e-6,
    ref_state: np.ndarray | None = None,
    floor: float = 1.0e-12,
) -> np.ndarray:
    """Build a 35-component absolute tolerance vector scaled to BSM2 state magnitudes.

    Keeps low-concentration states such as dissolved hydrogen (``S_h2 ~ 2.36e-7``)
    strictly below the ``-7.0e-6`` Monod pole even at coarse ``rtol`` values.
    """
    if not (np.isfinite(rtol) and rtol > 0.0):
        raise ValueError(f"rtol must be finite and > 0, got {rtol!r}")
    if not (np.isfinite(floor) and floor > 0.0):
        raise ValueError(f"floor must be finite and > 0, got {floor!r}")
    ref = BSM2_INITIAL_STATE if ref_state is None else np.asarray(ref_state, dtype=np.float64)
    if ref.shape != (N_STATES,) or not np.all(np.isfinite(ref)):
        raise ValueError(f"ref_state must be a finite ({N_STATES},) array, got shape {ref.shape}")
    return np.maximum(float(floor), 1.0e-2 * float(rtol) * np.maximum(np.abs(ref), 1.0e-8))


@dataclass
class StepResult:
    """Result of integrating ADM1 over a single control interval."""

    state: np.ndarray
    success: bool
    nfev: int
    nsteps: int
    wall_time_s: float
    error_code: int = 0
    error_msg: str = ""


VALID_BACKENDS: tuple[str, ...] = ("numba_sdirk4", "scipy_bdf", "scipy_radau", "scipy_lsoda")


class ADM1Solver:
    """Unified stiff ODE solver for Rosen & Jeppsson (2006) BSM2-ADM1."""

    def __init__(
        self,
        params: ADM1Params = DEFAULT_PARAMS,
        backend: BackendName = "numba_sdirk4",
        rtol: float = 1.0e-6,
        atol: float | Sequence[float] | np.ndarray | None = None,
        max_steps: int = 2000,
        atol_mode: AtolMode = "scalar",
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {VALID_BACKENDS}")
        if atol_mode not in ("scalar", "component"):
            raise ValueError(f"Unknown atol_mode {atol_mode!r}; expected 'scalar' or 'component'")
        if isinstance(rtol, bool) or not (np.isfinite(rtol) and float(rtol) > 0.0):
            raise ValueError(f"rtol must be finite and > 0, got {rtol!r}")
        if isinstance(max_steps, bool) or int(max_steps) < 1:
            raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
        if isinstance(atol, bool):
            raise ValueError(f"atol cannot be a boolean, got {atol!r}")

        self.params = params
        self.params_arr = params.to_array()
        self.backend = backend
        self.rtol = float(rtol)
        self.max_steps = int(max_steps)

        if isinstance(atol, (np.ndarray, Sequence)) and not isinstance(atol, (str, bytes)):
            atol_vec = np.asarray(atol, dtype=np.float64)
            if atol_vec.shape != (N_STATES,) or not (np.all(np.isfinite(atol_vec)) and np.all(atol_vec > 0.0)):
                raise ValueError(
                    f"Vector atol must be a finite, strictly positive ({N_STATES},) array, got shape {atol_vec.shape}"
                )
            self.atol_mode: AtolMode = "component"
            self.atol_vec: np.ndarray = atol_vec.copy()
            self.atol: float | np.ndarray = self.atol_vec.copy()
        elif atol_mode == "component":
            if atol is not None:
                raise ValueError(
                    "Cannot combine scalar atol with atol_mode='component'; "
                    "omit atol for default component scaling or pass a 35-element vector."
                )
            self.atol_mode = "component"
            self.atol_vec = default_component_atol(self.rtol)
            self.atol = self.atol_vec.copy()
        else:
            scalar_atol = 1.0e-8 if atol is None else float(atol)
            if not (np.isfinite(scalar_atol) and scalar_atol > 0.0):
                raise ValueError(f"Scalar atol must be finite and > 0, got {atol!r}")
            self.atol_mode = "scalar"
            self.atol = scalar_atol
            self.atol_vec = np.full(N_STATES, scalar_atol, dtype=np.float64)

        self._neg_floor_vec = -np.maximum(1.0e-6, 100.0 * self.atol_vec)
        self._neg_floor = float(np.min(self._neg_floor_vec))
        self.total_calls: int = 0
        self.total_failures: int = 0

    @property
    def failure_rate(self) -> float:
        return self.total_failures / self.total_calls if self.total_calls > 0 else 0.0

    def reset_stats(self) -> None:
        self.total_calls = 0
        self.total_failures = 0

    def step(
        self,
        y0: np.ndarray,
        dt: float,
        q_in: float,
        influent: np.ndarray,
    ) -> StepResult:
        """Advance state y0 by dt [days] under constant q_in and influent concentrations."""
        self.total_calls += 1
        y0_arr = np.asarray(y0, dtype=np.float64)
        inf_arr = np.asarray(influent, dtype=np.float64)

        if y0_arr.shape != (N_STATES,) or inf_arr.shape != (N_INFLUENT,):
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, 0.0, -10, "Invalid state/influent shape")
        if not (np.isfinite(dt) and float(dt) >= 0.0):
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, 0.0, -12, "Non-finite or negative dt")
        if not (np.all(np.isfinite(y0_arr)) and np.all(np.isfinite(inf_arr)) and np.isfinite(q_in) and q_in >= 0.0):
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, 0.0, -11, "Non-finite input or negative flow")
        if float(dt) == 0.0:
            return StepResult(np.maximum(y0_arr.copy(), 0.0), True, 0, 0, 0.0, 0, "")

        t0 = time.perf_counter()
        if self.backend == "numba_sdirk4":
            y_out, status, nfev, nsteps = integrate_sdirk4_vec(
                y0_arr,
                float(dt),
                float(q_in),
                inf_arr,
                self.params_arr,
                self.rtol,
                self.atol_vec,
                self.max_steps,
                0.0,
            )
            elapsed = time.perf_counter() - t0
            valid = (
                (status == 0)
                and bool(np.all(np.isfinite(y_out)))
                and bool(np.all(y_out >= self._neg_floor_vec))
            )
            if not valid:
                self.total_failures += 1
                msg_map = {
                    -1: "NaN/Inf in RHS or Newton iteration",
                    -2: "Step-size underflow",
                    -3: f"Exceeded max_steps={self.max_steps}",
                    -4: "Singular Jacobian/iteration matrix",
                }
                msg = msg_map.get(status, f"Unphysical state (non-finite or below neg_floor)")
                return StepResult(y0_arr.copy(), False, int(nfev), int(nsteps), elapsed, int(status), msg)
            y_out = np.maximum(y_out, 0.0)
            return StepResult(y_out, True, int(nfev), int(nsteps), elapsed, 0, "")

        # SciPy reference backends
        method_map = {
            "scipy_bdf": "BDF",
            "scipy_radau": "Radau",
            "scipy_lsoda": "LSODA",
        }
        method = method_map[self.backend]
        scipy_atol = self.atol_vec if self.atol_mode == "component" else float(self.atol)
        try:
            sol = solve_ivp(
                lambda t, y: adm1_rhs_numpy(t, y, float(q_in), inf_arr, self.params),
                (0.0, float(dt)),
                y0_arr,
                method=method,
                rtol=self.rtol,
                atol=scipy_atol,
            )
            elapsed = time.perf_counter() - t0
            y_out = sol.y[:, -1] if sol.y.size > 0 else y0_arr.copy()
            valid = (
                bool(sol.success)
                and (sol.y.size > 0)
                and bool(np.all(np.isfinite(sol.y)))
                and bool(np.all(sol.y >= self._neg_floor_vec[:, None]))
            )
            if not valid:
                self.total_failures += 1
                err_msg = (
                    "Unphysical state (non-finite or below neg_floor)"
                    if bool(sol.success)
                    else str(sol.message)
                )
                return StepResult(
                    y0_arr.copy(),
                    False,
                    int(sol.nfev),
                    int(len(sol.t) - 1),
                    elapsed,
                    -5,
                    err_msg,
                )
            y_out = np.maximum(y_out, 0.0)
            return StepResult(y_out, True, int(sol.nfev), int(len(sol.t) - 1), elapsed, 0, "")
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, elapsed, -6, f"Solver exception: {exc}")
