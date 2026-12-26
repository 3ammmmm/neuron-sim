"""pgs_joint_rows as a row-family solve of method="pgs": connect and weld rows of two free boxes in body space."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_compliant_joint import (BOXES, JOINT_ROWS, JOINTS, QPOS, QVEL, body_rows,
                                                     joint_rows_active)


def test_pgs_joint_rows_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('joint_rows',)), BOXES, QPOS, QVEL, extra=JOINTS)
    state, args, jac, response = body_rows()
    data = state.data
    active = joint_rows_active(data)
    rows = JOINT_ROWS
    jac, response = jac[:, rows], response[:, rows]
    target = np.einsum('erv,ev->er', data.efc_J[:, rows], data.qvel) + state.dt * data.efc_aref[:, rows]
    shape = active.shape
    result = ops.reference('pgs_joint_rows')(args['cvel'], jac, response, target, np.full(shape, -np.inf),
                                             np.full(shape, np.inf), active, np.zeros(shape), np.zeros(shape, bool),
                                             np.arange(shape[1]), args['iterations'])
    expected = np.einsum('erv,er->ev', data.efc_J[:, rows], result.impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_valid', 'pgs_impulse')
    assert_array_equal(history['pgs_valid'], active)
    assert_allclose(history['pgs_impulse'], result.impulse, rtol=1e-9, atol=1e-12)
