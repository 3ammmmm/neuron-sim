"""pgs_joint_dry_friction as a row-family solve of method="pgs": friction loss by the operator, the rest mixed."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType
from tests.solver.pgs.test_pgs_solve import EQUALITY, MIXED
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_coupled_sweep import POSITION, SPEED, mixed_inputs, remaining


def test_pgs_joint_dry_friction_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('dry_friction',)), MIXED, POSITION, SPEED, extra=EQUALITY)
    state, args = mixed_inputs()
    taken = np.broadcast_to(args['efc_type'] == ConstraintType.FRICTION_DOF, args['efc_active'].shape)
    valid = args['efc_active'] & taken
    assert valid.any() and (args['efc_active'] & ~taken).any()
    jac = np.where(valid[..., None], args['efc_J'], 0)
    response = np.einsum('evw,erw->erv', args['inv_mass'], jac)
    result = ops.reference('pgs_joint_dry_friction')(args['qvel'], jac, response, args['efc_frictionloss'], state.dt,
                                                     valid, np.zeros(valid.shape), args['iterations'])
    rest, rest_impulse = remaining(args, taken)
    expected = (np.einsum('erv,er->ev', jac, result.impulse) + rest) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_impulse')['pgs_impulse']
    assert_allclose(history, np.where(taken, result.impulse, rest_impulse), rtol=1e-9, atol=1e-12)
