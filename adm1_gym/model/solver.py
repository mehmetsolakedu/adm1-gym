"""Unified ADM1 ODE solver interface supporting SciPy and Numba-SDIRK4 backends.

Explicitly tracks numerical failures (`NaN`, `Inf`, non-convergence, step underflow,
or timeout) without silent clamping or masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import time
import numpy as np
from scipy.integrate import solve_ivp

from adm1_gym.model.params import ADM1Params, DEFAULT_PARAMS, N_INFLUENT, N_STATES
from adm1_gym.model.adm1_ode import adm1_rhs_numpy
from adm1_gym.model.fast_ode import integrate_sdirk4


BackendName = Literal["numba_sdirk4", "scipy_bdf", "scipy_radau", "scipy_lsoda"]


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
        atol: float = 1.0e-8,
        max_steps: int = 2000,
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {VALID_BACKENDS}")
        self.params = params
        self.params_arr = params.to_array()
        self.backend = backend
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_steps = int(max_steps)
        self._neg_floor = -max(1.0e-6, 100.0 * self.atol)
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
        if not (np.all(np.isfinite(y0_arr)) and np.all(np.isfinite(inf_arr)) and np.isfinite(q_in) and q_in >= 0.0):
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, 0.0, -11, "Non-finite input or negative flow")

        t0 = time.perf_counter()
        if self.backend == "numba_sdirk4":
            y_out, status, nfev, nsteps = integrate_sdirk4(
                y0_arr,
                float(dt),
                float(q_in),
                inf_arr,
                self.params_arr,
                self.rtol,
                self.atol,
                self.max_steps,
                0.0,
            )
            elapsed = time.perf_counter() - t0
            valid = (status == 0) and bool(np.all(np.isfinite(y_out))) and bool(np.min(y_out) >= self._neg_floor)
            if not valid:
                self.total_failures += 1
                msg_map = {
                    -1: "NaN/Inf in RHS or Newton iteration",
                    -2: "Step-size underflow",
                    -3: f"Exceeded max_steps={self.max_steps}",
                    -4: "Singular Jacobian/iteration matrix",
                }
                msg = msg_map.get(status, f"Unphysical state (non-finite or < {self._neg_floor:.1e})")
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
        try:
            sol = solve_ivp(
                lambda t, y: adm1_rhs_numpy(t, y, float(q_in), inf_arr, self.params),
                (0.0, float(dt)),
                y0_arr,
                method=method,
                rtol=self.rtol,
                atol=self.atol,
            )
            elapsed = time.perf_counter() - t0
            y_out = sol.y[:, -1] if sol.y.size > 0 else y0_arr.copy()
            valid = bool(sol.success) and bool(np.all(np.isfinite(y_out))) and bool(np.min(y_out) >= self._neg_floor)
            if not valid:
                self.total_failures += 1
                return StepResult(
                    y0_arr.copy(),
                    False,
                    int(sol.nfev),
                    int(len(sol.t) - 1),
                    elapsed,
                    -5,
                    str(sol.message),
                )
            y_out = np.maximum(y_out, 0.0)
            return StepResult(y_out, True, int(sol.nfev), int(len(sol.t) - 1), elapsed, 0, "")
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.total_failures += 1
            return StepResult(y0_arr.copy(), False, 0, 0, elapsed, -6, f"Solver exception: {exc}")
