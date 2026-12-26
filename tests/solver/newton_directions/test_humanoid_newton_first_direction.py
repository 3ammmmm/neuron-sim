# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: first humanoid search direction.

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.solver.newton_directions.test_humanoid_first_direction import PYRAMID, QUADRATIC, TABLE, metrics, mjref
from tests.solver.core.test_newton_initial_choice import _candidate_cost


def _compare(field, actual, expected):
    bounds = TABLE.lookup('solve_newton@training', field, 'kernel')
    return metrics.check_array(field, actual, expected, *bounds, np.float32)


@pytest.fixture(scope='module')
def snapshot():
    dtype = np.float32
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
    variants = []
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(mjm, reference, mass)
    jac = mjref.efc_J_dense(mjm, reference)
    for original in (True, False):
        warm = rows.qacc_warmstart if original else 2 * rows.qacc_smooth - rows.qacc_warmstart
        data = rows.replace(qacc_warmstart=warm)
        probe = copy.copy(reference)
        candidates = warm[0].astype(np.float64), data.qacc_smooth[0].astype(np.float64)
        costs = [_candidate_cost(mjm, probe, candidate) for candidate in candidates]
        use_warm = costs[0] <= costs[1]
        assert use_warm == original
        start = candidates[0] if use_warm else candidates[1]
        mujoco.mj_constraintUpdate(mjm, probe, jac @ start - probe.efc_aref, None)
        grad = mass @ start - probe.qfrc_smooth - jac.T @ probe.efc_force
        active = probe.efc_state == QUADRATIC
        weights = probe.efc_D * active
        direction = np.linalg.solve(mass + jac.T @ (weights[:, None] * jac), -grad)
        contact = probe.efc_type == PYRAMID
        assert bool(weights[contact] @ np.square(jac[contact] @ direction) > 0) == original
        numpy_ref = newton_initial_limit_direction(model, data)
        variants.append((data, (start, grad, direction),
                         (numpy_ref.qacc[0], numpy_ref.grad[0], numpy_ref.direction[0])))
        if original:
            without_contact = mass + jac[~contact].T @ (weights[~contact, None] * jac[~contact])
            for incomplete in (mass, without_contact):
                wrong = np.linalg.solve(incomplete, -grad).astype(dtype)
                result = _compare('qacc', wrong[None], direction[None])
                assert np.isfinite(result.err) and result.err > result.tol, result.line()
    return model, variants

