# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: first humanoid search direction.
"""Compare the Newton direction before line search, not the converged qacc."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.solver.core.test_newton_initial_choice import _candidate_cost

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref

TABLE = metrics.Tolerances.load().for_model('humanoid')
PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL.value
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC.value


def _reference_system(mjm, reference, dtype):
    warm, smooth = (value.astype(dtype).astype(np.float64)
                    for value in (reference.qacc_warmstart, reference.qacc_smooth))
    use_warm = _candidate_cost(mjm, copy.copy(reference), warm) <= _candidate_cost(mjm, copy.copy(reference), smooth)
    start = warm if use_warm else smooth
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, reference, mass)
    jac = mjref.efc_J_dense(mjm, reference)
    mujoco.mj_constraintUpdate(mjm, reference, jac @ start - reference.efc_aref, None)
    grad = mass @ start - reference.qfrc_smooth - jac.T @ reference.efc_force
    hessian = mass.copy()
    active = reference.efc_state == QUADRATIC
    for row in np.flatnonzero(active):
        hessian += reference.efc_D[row] * np.outer(jac[row], jac[row])
    direction = np.linalg.solve(hessian, -grad)
    contact = active & (reference.efc_type == PYRAMID)
    assert reference.efc_D[contact] @ np.square(jac[contact] @ direction) > 0
    return use_warm, start, direction


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def system(request):
    dtype = request.param
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, dtype)
    mjm, source = initial.restore()
    reference, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    before = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, before, initial.state.astype(np.float64), INTEGRATION)
    mujoco.mj_fwdKinematics(mjm, before)
    mujoco.mj_makeM(mjm, before)
    mujoco.mj_factorM(mjm, before)
    assert before.ncon == before.nefc == 0 and trace.active_geom_pairs
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.put_data(mjm, [before], model, dtype).replace(
        qfrc_smooth=reference.qfrc_smooth[None].astype(dtype), qacc_smooth=reference.qacc_smooth[None].astype(dtype))
    contacts = run_segment(model, inputs, 'contact_assemble', device='reference')
    rows = run_segment(model, contacts, 'constraint_assemble', device='reference')
    selected = newton_initial_limit_direction(model, rows)
    use_warm, start, expected = _reference_system(mjm, reference, dtype)
    assert selected.use_warmstart[0] == use_warm
    np.testing.assert_array_equal(selected.qacc[0], start)
    ctx = init_context(model, rows, selected.qacc)
    grad = newton_generalized_gradient(model, rows, selected.qacc, ctx.efc_force).grad
    active = rows.efc_active[0] & ctx.active[0]
    assert np.any(active & (rows.efc_type[0] == PYRAMID))
    jac = rows.efc_J[0, active]
    curvature = jac.T @ (rows.efc_D[0, active, None] * jac)
    return mass_base(model, rows), curvature, grad, expected[None], dtype


@pytest.mark.parametrize('mass_only', [False, True], ids=['all-active-rows', 'mass-only'])
def test_first_direction(system, mass_only):
    mass, curvature, grad, expected, dtype = system
    direction = newton_direction(mass if mass_only else mass + curvature, grad)
    bounds = TABLE.lookup('solve_newton@training', 'qacc', np.dtype(dtype).name)
    result = metrics.check_array('qacc', direction, expected, *bounds, dtype)
    if mass_only:
        assert not result.ok and np.isfinite(result.err) and result.err > result.tol, result.line()
    else:
        assert result.ok, result.line()
