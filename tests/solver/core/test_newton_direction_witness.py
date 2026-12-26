# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed equality-only Newton direction.
"""One Newton direction on a quadratic: the exact step length is one."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m

MODEL_XML = """<mujoco>
  <option solver="Newton" iterations="1" jacobian="dense" tolerance="0">
    <flag warmstart="disable" island="disable"/>
  </option>
  <worldbody><body>
    <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
    <geom size=".125" mass="2"/>
  </body></worldbody>
  <equality>
    <joint joint1="x" joint2="y" polycoef="0 1 0 0 0" solimp=".5 .5 .001"/>
    <joint joint1="y" solimp=".75 .75 .001"/>
  </equality>
</mujoco>"""


def newton_witness(active=True):
    """Return the fixed C model and forwarded state; only the equality mask varies."""
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    state = mujoco.MjData(model)
    state.eq_active[:] = active
    state.qfrc_applied[:] = [6, -2]
    mujoco.mj_forward(model, state)
    return model, state


def expected_direction(model, state, qacc):
    """Independent dense solve using C's mass and its compact (present-only) rows."""
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, state, mass)
    jac = state.efc_J.reshape(state.nefc, model.nv)
    weighted_jt = jac.T * state.efc_D
    grad = mass @ qacc - state.qfrc_smooth + weighted_jt @ (jac @ qacc - state.efc_aref)
    return np.linalg.solve(mass + weighted_jt @ jac, -grad), np.linalg.solve(mass, -grad)


def _reference_direction(model, state, qacc, dtype):
    numpy_ref = loader.put_model(model).cast(dtype)
    data = loader.put_data(model, [state], numpy_ref, dtype)
    ctx = init_context(numpy_ref, data, qacc.astype(dtype)[None])
    grad = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    weighted_jac = (ctx.active * data.efc_D)[..., None] * data.efc_J
    hessian = full_m(numpy_ref, data) + data.efc_J.swapaxes(1, 2) @ weighted_jac
    lower, failed = _chol.factor(hessian)
    assert not failed.any()
    return _chol.solve(lower, -grad)[0]


def _check(actual, expected):
    assert_fields({'qacc': actual}, {'qacc': expected}, 'solve_newton@training', dtype=actual.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_active_newton_step(dtype):
    model, state = newton_witness()
    assert state.ne == state.nefc == 2
    assert state.solver_niter[0] == 1
    start = state.qacc_smooth
    expected, _ = expected_direction(model, state, start)
    direction = _reference_direction(model, state, start, dtype)
    _check(direction, expected)
    _check(start.astype(dtype) + direction, state.qacc)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_inactive_mass_step(dtype):
    model, state = newton_witness(active=False)
    assert state.nefc == 0
    np.testing.assert_array_equal(state.qacc, state.qacc_smooth)
    start = np.zeros_like(state.qacc)
    expected, mass_only = expected_direction(model, state, start)
    assert np.any(expected)
    np.testing.assert_array_equal(expected, mass_only)
    direction = _reference_direction(model, state, start, dtype)
    _check(direction, expected)
    _check(start.astype(dtype) + direction, state.qacc)


def test_mass_only_direction_rejected():
    model, state = newton_witness()
    expected, mass_only = expected_direction(model, state, state.qacc_smooth)
    assert np.linalg.matrix_rank(np.stack([expected, mass_only])) == 2
    with pytest.raises(AssertionError, match=r'qacc: .* > '):
        _check(state.qacc_smooth + mass_only, state.qacc)
