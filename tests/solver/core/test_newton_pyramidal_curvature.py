# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""Check the constraint part of the Newton Hessian against C force increments."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver


@pytest.fixture(scope='module')
def assembled():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="pyramidal" jacobian="dense" solver="Newton"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .099"><freejoint/><geom size=".1" mass="1"/></body>
      </worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    return mjm, source


def c_probe(mjm, source, qacc):
    probe = copy.copy(source)
    residual = np.empty(probe.nefc)
    mujoco.mj_mulJacVec(mjm, probe, residual, qacc)
    residual -= probe.efc_aref
    mujoco.mj_constraintUpdate(mjm, probe, residual, None)
    return probe, residual


def check_force(actual, reference):
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': reference},
                          'solve_newton@training', dtype=actual.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('tangent', [1, 2], ids=['first-edge-pair', 'second-edge-pair'])
def test_pyramidal_curvature(assembled, dtype, tangent):
    mjm, source = assembled
    assert source.ncon == 1
    contact = source.contact[0]
    assert contact.dim == 3
    rows = contact.efc_address + np.arange(2 * (contact.dim - 1))
    np.testing.assert_array_equal(rows, np.arange(source.nefc))
    np.testing.assert_array_equal(source.efc_id[rows], 0)
    np.testing.assert_array_equal(source.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)

    frame = contact.frame.reshape(3, 3)
    qacc = np.zeros(mjm.nv)
    qacc[:3] = 16 * frame[1] - 4 * frame[0]
    step = np.zeros_like(qacc)
    step[:3] = frame[tangent]
    base, residual = c_probe(mjm, source, qacc)
    shifted, shifted_residual = c_probe(mjm, source, qacc + step)
    assert np.all(np.abs(residual) > 2 * np.abs(shifted_residual - residual))
    np.testing.assert_array_equal(shifted.efc_state, base.efc_state)
    quadratic = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    satisfied = mujoco.mjtConstraintState.mjCNSTRSTATE_SATISFIED
    np.testing.assert_array_equal(base.efc_state[rows], [satisfied, quadratic, quadratic, quadratic])
    pair = rows.reshape(-1, 2)[tangent - 1]
    force_step = shifted.efc_force[pair] - base.efc_force[pair]
    assert force_step[0] != force_step[1]

    jacobian = base.efc_J.reshape(base.nefc, mjm.nv)[rows]
    weights = np.where(base.efc_state[rows] == quadratic, base.efc_D[rows], 0)
    curvature = jacobian.T @ (weights[:, None] * jacobian)
    check_force(base.qfrc_constraint - curvature @ step, shifted.qfrc_constraint)

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    for trial, reference in ((qacc, base), (qacc + step, shifted)):
        ctx = _solver.init_context(model, data, trial[None].astype(dtype))
        check_force(ctx.qfrc_constraint[0], reference.qfrc_constraint)
