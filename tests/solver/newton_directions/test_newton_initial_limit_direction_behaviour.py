# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: contact rows only.
"""Check the contact-only change to raw M at the selected humanoid Newton start."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.solver.core.test_newton_initial_choice import _candidate_cost

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref

TABLE = metrics.Tolerances.load().for_model('humanoid')
PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL.value
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC.value


def _contact_force_changes(mjm, reference, qacc, indices, jacobian):
    residual = jacobian @ qacc - reference.efc_aref
    mujoco.mj_constraintUpdate(mjm, reference, residual, None)
    active = reference.efc_state[indices] == QUADRATIC
    base_force = reference.efc_force[indices].copy()
    changes = []
    trial = copy.copy(reference)
    for column in jacobian.T:
        assert np.all(np.abs(column[indices]) < np.abs(residual[indices]))
        mujoco.mj_constraintUpdate(mjm, trial, residual + column, None)
        np.testing.assert_array_equal(trial.efc_state[indices], reference.efc_state[indices])
        changes.append((trial.efc_force[indices] - base_force) @ jacobian[indices])
    return active, np.stack(changes)


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def snapshot(request):
    dtype = request.param
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, dtype)
    mjm, source = initial.restore()
    assert mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    reference, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    before = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, before, initial.state.astype(np.float64), INTEGRATION)
    mujoco.mj_fwdKinematics(mjm, before)
    mujoco.mj_makeM(mjm, before)
    mujoco.mj_factorM(mjm, before)
    assert before.ncon == before.nefc == 0
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.put_data(mjm, [before], model, dtype).replace(
        qfrc_smooth=reference.qfrc_smooth[None].astype(dtype), qacc_smooth=reference.qacc_smooth[None].astype(dtype))
    contacts = run_segment(model, inputs, 'contact_assemble', device='reference')
    rows = run_segment(model, contacts, 'constraint_assemble', device='reference')
    selected = newton_initial_limit_direction(model, rows)
    warm, smooth = (candidate.astype(dtype).astype(np.float64)
                    for candidate in (reference.qacc_warmstart, reference.qacc_smooth))
    use_warm = _candidate_cost(mjm, copy.copy(reference), warm) <= _candidate_cost(mjm, copy.copy(reference), smooth)
    qacc = warm if use_warm else smooth
    assert selected.use_warmstart[0] == use_warm
    testing.assert_fields({'qacc': selected.qacc[0]}, {'qacc': qacc}, 'solve_newton@training', 'humanoid', dtype)

    owners = np.flatnonzero(reference.contact.efc_address >= 0)
    np.testing.assert_array_equal(reference.contact.geom[owners], trace.active_geom_pairs)
    indices = np.flatnonzero(reference.efc_type >= mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS.value)
    assert indices.size and np.all(reference.efc_type[indices] == PYRAMID)
    jacobian = mjref.efc_J_dense(mjm, reference)
    active, changes = _contact_force_changes(mjm, reference, qacc, indices, jacobian)
    mask = rows.efc_active[0] & (rows.efc_type[0] == PYRAMID)
    assert mask.sum() == indices.size
    for owner in owners:
        pair = reference.contact.geom[owner]
        slot, = np.flatnonzero((contacts.contact_cand[0] >= 0) & (contacts.contact_geom[0] == pair).all(axis=1))
        edges = mask & (rows.efc_id[0] == slot)
        group = reference.efc_id[indices] == owner
        np.testing.assert_array_equal(indices[group], reference.contact.efc_address[owner] +
                                      np.arange(2 * (reference.contact.dim[owner] - 1)))
        np.testing.assert_array_equal(selected.active[0, edges], active[group])
        testing.assert_fields({'efc_J': rows.efc_J[0, edges]}, {'efc_J': jacobian[indices[group]]},
                              'constraint_assemble', 'humanoid', dtype)
    assert active.any() and changes.any(), 'original start must witness nonzero contact curvature'
    base = mass_base(model, rows)[0]
    expected_mass = np.empty_like(base, dtype=np.float64)
    mujoco.mj_fullM(mjm, reference, expected_mass)
    testing.assert_fields({'M': base}, {'M': expected_mass}, 'crb', 'humanoid', dtype)
    return rows, base, mask & selected.active[0], changes


def _compare(rows, base, mask, expected):
    jacobian = rows.efc_J[0, mask]
    updated = base + jacobian.T @ (rows.efc_D[0, mask, None] * jacobian)
    force_changes = -(updated - base).T
    bounds = TABLE.lookup('solve_newton@training', 'qfrc_constraint', base.dtype.name)
    return metrics.check_array('qfrc_constraint', force_changes, expected, *bounds, base.dtype)


def test_contact_curvature(snapshot):
    result = _compare(*snapshot)
    assert result.ok, result.line()


def test_omitted_contact(snapshot):
    rows, base, mask, expected = snapshot
    owner = rows.efc_id[0, np.flatnonzero(mask)[0]]
    result = _compare(rows, base, mask & (rows.efc_id[0] != owner), expected)
    assert not result.ok and np.isfinite(result.err) and result.err > result.tol, result.line()
