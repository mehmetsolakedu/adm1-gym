"""Unit tests for BSM2-ADM1 physics, mass conservation, and stiff ODE solvers."""

from __future__ import annotations

import numpy as np
import pytest

from adm1_gym.model import (
    ADM1Solver,
    BSM2_INFLUENT,
    BSM2_INITIAL_STATE,
    BSM2_Q_IN,
    BSM2_STEADY_STATE_REF,
    DEFAULT_PARAMS,
    STATE_NAMES,
    adm1_rhs_numpy,
    compute_cod_balance,
    compute_observables,
)


def test_bsm2_steady_state_matches_published_reference() -> None:
    solver = ADM1Solver(backend="numba_sdirk4", rtol=1e-9, atol=1e-11, max_steps=10000)
    res = solver.step(BSM2_INITIAL_STATE, 200.0, BSM2_Q_IN, BSM2_INFLUENT)
    assert res.success, res.error_msg
    for i, name in enumerate(STATE_NAMES):
        ref = BSM2_STEADY_STATE_REF[name]
        assert abs(res.state[i] - ref) < 1.0e-5, f"{name}: got {res.state[i]}, ref {ref}"
    obs = compute_observables(res.state)
    assert abs(obs["S_H_ion"] - BSM2_STEADY_STATE_REF["S_H_ion"]) < 1.0e-11
    assert abs(obs["pH"] - 7.4655) < 0.002


def test_instantaneous_cod_mass_balance() -> None:
    dy = adm1_rhs_numpy(0.0, BSM2_INITIAL_STATE, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)
    bal = compute_cod_balance(BSM2_INITIAL_STATE, dy, BSM2_Q_IN, BSM2_INFLUENT, DEFAULT_PARAMS)
    assert bal["cod_relative_error"] < 1.0e-12


def test_numba_sdirk4_matches_scipy_radau_dynamically() -> None:
    s_fast = ADM1Solver(backend="numba_sdirk4", rtol=1e-6, atol=1e-8)
    s_ref = ADM1Solver(backend="scipy_radau", rtol=1e-9, atol=1e-11)
    y_f = BSM2_INITIAL_STATE.copy()
    y_r = BSM2_INITIAL_STATE.copy()
    inf = BSM2_INFLUENT.copy()
    inf[0] += 12.0
    inf[13] += 35.0
    for _ in range(20):
        rf = s_fast.step(y_f, 0.25, 220.0, inf)
        rr = s_ref.step(y_r, 0.25, 220.0, inf)
        assert rf.success and rr.success
        y_f, y_r = rf.state, rr.state
    rel_err = np.max(np.abs(y_f - y_r) / np.maximum(np.abs(y_r), 1e-8))
    assert rel_err < 1.0e-5


def test_solver_explicitly_reports_failures_without_masking() -> None:
    solver = ADM1Solver(backend="numba_sdirk4", rtol=1e-6, atol=1e-8)
    res_nan = solver.step(np.full(35, np.nan), 0.25, 170.0, BSM2_INFLUENT)
    assert not res_nan.success
    res_neg = solver.step(BSM2_INITIAL_STATE, 0.25, -10.0, BSM2_INFLUENT)
    assert not res_neg.success
    assert solver.total_failures == 2
    assert solver.failure_rate == pytest.approx(1.0)
