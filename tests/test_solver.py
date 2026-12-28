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
    default_component_atol,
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
    assert abs(obs["S_co2"] - BSM2_STEADY_STATE_REF["S_co2"]) < 1.0e-5
    assert abs(obs["S_nh4_ion"] - BSM2_STEADY_STATE_REF["S_nh4_ion"]) < 1.0e-5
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
    res_neg_dt = solver.step(BSM2_INITIAL_STATE, -0.25, 170.0, BSM2_INFLUENT)
    assert not res_neg_dt.success and res_neg_dt.error_code == -12
    res_nan_dt = solver.step(BSM2_INITIAL_STATE, float("nan"), 170.0, BSM2_INFLUENT)
    assert not res_nan_dt.success and res_nan_dt.error_code == -12
    assert solver.total_failures == 4
    assert solver.failure_rate == pytest.approx(1.0)

    # Zero dt succeeds cleanly without stepping; boolean/non-positive solver args fail fast
    res_zero = solver.step(BSM2_INITIAL_STATE, 0.0, 170.0, BSM2_INFLUENT)
    assert res_zero.success and res_zero.nsteps == 0
    with pytest.raises(ValueError):
        ADM1Solver(atol=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ADM1Solver(rtol=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ADM1Solver(max_steps=0)


def test_component_vector_atol_prevents_coarse_rtol_failure_and_validates_inputs() -> None:
    # Input validation (fail-fast)
    with pytest.raises(ValueError):
        ADM1Solver(atol=np.ones(10))
    with pytest.raises(ValueError):
        ADM1Solver(atol=-1e-8)
    with pytest.raises(ValueError):
        ADM1Solver(atol_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ADM1Solver(atol=1e-5, atol_mode="component")

    vec = default_component_atol(rtol=1e-3)
    assert vec.shape == (35,)
    assert np.all(vec > 0.0)
    # Dissolved hydrogen S_h2 (index 7) stays strictly below -7e-6 Monod pole threshold
    assert 100.0 * vec[7] < 1.0e-6

    # Single-step shock at rtol=1e-4: scalar atol=1e-6 exceeds max_steps in SDIRK4, while component atol succeeds
    inf_shock = BSM2_INFLUENT.copy()
    inf_shock[0] += 15.0
    inf_shock[13] += 40.0
    inf_shock[24] = 0.020
    inf_shock[25] = 0.045

    s_sdirk_c4 = ADM1Solver(backend="numba_sdirk4", rtol=1e-4, atol_mode="component")
    r4 = s_sdirk_c4.step(BSM2_INITIAL_STATE, 0.25, 220.0, inf_shock)
    assert r4.success and np.all(np.isfinite(r4.state)) and r4.state[7] > 0.0

    # Multi-step shock at rtol=1e-5 with component atol matches rtol=1e-8 reference closely
    s_vec = ADM1Solver(backend="numba_sdirk4", rtol=1e-5, atol_mode="component")
    s_ref = ADM1Solver(backend="numba_sdirk4", rtol=1e-8, atol_mode="component")
    y_v, y_r = BSM2_INITIAL_STATE.copy(), BSM2_INITIAL_STATE.copy()
    for _ in range(40):
        rv = s_vec.step(y_v, 0.25, 220.0, inf_shock)
        rr = s_ref.step(y_r, 0.25, 220.0, inf_shock)
        assert rv.success and rr.success
        y_v, y_r = rv.state, rr.state
    assert abs(compute_observables(y_v)["pH"] - compute_observables(y_r)["pH"]) < 1.0e-3

    # Scalar atol=1e-5 at rtol=1e-3 drives S_h2 negative while SciPy reports sol.success=True;
    # ADM1Solver must reject it with an explicit unphysical-state error rather than sol.message
    s_bdf_bad = ADM1Solver(backend="scipy_bdf", rtol=1e-3, atol=1e-5)
    rb_bad = s_bdf_bad.step(BSM2_INITIAL_STATE, 0.25, BSM2_Q_IN, BSM2_INFLUENT)
    assert not rb_bad.success
    assert "Unphysical state" in rb_bad.error_msg and "successfully" not in rb_bad.error_msg

    # Explicit 35-element vector atol succeeds cleanly in SciPy BDF within the charge-balance regime (rtol=1e-5)
    vec5 = default_component_atol(rtol=1e-5)
    s_bdf = ADM1Solver(backend="scipy_bdf", rtol=1e-5, atol=vec5)
    rb_shock = s_bdf.step(BSM2_INITIAL_STATE, 0.25, 220.0, inf_shock)
    assert rb_shock.success and np.all(np.isfinite(rb_shock.state)) and rb_shock.state[7] > 0.0
