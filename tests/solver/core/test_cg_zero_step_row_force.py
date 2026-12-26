from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver

MODEL = 'quadratic_frictionloss'


def c_point(mjm, source, model, qacc):
    point = copy(source)
    point.qacc[:] = qacc
    residual = np.empty(point.nefc)
    mujoco.mj_mulJacVec(mjm, point, residual, point.qacc)
    mujoco.mj_constraintUpdate(mjm, point, residual - point.efc_aref, None)
    return loader.put_data(mjm, [point], model)


def build(dtype=np.float64):
    mjm = testing.model(MODEL)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    reference_model = model.cast(dtype)
    data = loader.put_data(mjm, [source], reference_model, dtype)
    row = np.flatnonzero(source.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)[0]
    dof = source.efc_id[row]
    offset = 0.5 * source.efc_R[row] * source.efc_frictionloss[row]
    current = source.qacc_smooth.copy()
    current[dof] = source.efc_aref[row] - offset
    candidate = current.copy()
    candidate[dof] += 2 * offset
    return reference_model, data, c_point(mjm, source, model, current), c_point(mjm, source, model, candidate)


def check(qacc, efc_force, expected):
    testing.assert_fields(dict(qacc=qacc, efc_force=efc_force),
                          dict(qacc=expected.qacc, efc_force=expected.efc_force),
                          'solve_cg@training', MODEL, qacc.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('alpha', [pytest.param(0, id='zero-step'), pytest.param(1, id='candidate')])
def test_point_update(dtype, alpha):
    model, data, current, candidate = build(dtype)
    start = current.qacc.astype(dtype)
    direction = (candidate.qacc - current.qacc).astype(dtype)
    ctx = _solver.init_context(model, data, start + alpha * direction)
    check(ctx.qacc, ctx.efc_force, candidate if alpha else current)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_step_rejects_candidate_force(dtype):
    model, data, current, candidate = build(dtype)
    friction = data.efc_active & (data.efc_frictionloss > 0)
    assert np.any(current.efc_force[friction] * candidate.efc_force[friction] < 0)
    ctx = _solver.init_context(model, data, candidate.qacc.astype(dtype))
    check(ctx.qacc, ctx.efc_force, candidate)
    with pytest.raises(AssertionError, match='^efc_force:'):
        check(current.qacc.astype(dtype), ctx.efc_force, current)
