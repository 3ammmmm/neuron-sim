"""pgs_normal_patch as the contact solve of method="pgs": one patch (box on the floor) against the operator."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, generalized, stepped


def patch_normal(args):
    """Normal impulses (E,C) and exit velocities of the single patch of the box, slots in order."""
    slots = np.flatnonzero(args['valid'][0])
    frame = args['frame']
    impulse, velocity, _, _ = ops.reference('pgs_normal_patch')(
        args['body_id'][:, None, slots], frame[:, None, slots, 0], args['arm'][:, None, slots],
        args['valid'][:, None, slots], args['cvel'], args['inv_mass'], args['inv_inertia'], args['iterations'])
    load = np.zeros(args['valid'].shape)
    load[:, slots] = impulse[:, 0]
    return load, velocity, slots


def test_pgs_normal_patch_contact_solve():
    sim = stepped(Options(method='pgs', pgs_contact='normal_patch'))
    state, args, linear, angular = free_inputs()
    load, _, slots = patch_normal(args)
    assert len(slots) > 1
    point = load[..., None] * args['frame'][..., 0, :]
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    generalized(args, linear, angular, point) / state.dt, rtol=1e-9, atol=1e-9)
