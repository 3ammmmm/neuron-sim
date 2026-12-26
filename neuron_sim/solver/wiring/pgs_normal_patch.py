"""pgs_normal_patch in place of pgs_rigid_step: frictionless block PGS per contact patch.

A patch is the set of contacts of one geom pair in this step, in slot order; it is found again
every step. No friction and no warm start: the contact history is written empty every step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs


def normal(state, args):
    """Normal impulse per contact (E,C), body velocities after the normal solve and patch index (E,C)."""
    valid, frame = args['valid'], args['frame']
    patch, row = _pgs.patches(state, valid)
    impulse, velocity, _, _ = ops.reference('pgs_normal_patch')(
        _pgs.pack(args['body_id'], patch, row), _pgs.pack(frame[..., 0, :], patch, row),
        _pgs.pack(args['arm'], patch, row), _pgs.pack(valid, patch, row), args['cvel'], args['inv_mass'],
        args['inv_inertia'], args['iterations'])
    return _pgs.unpack(impulse, patch, row), velocity, patch


def step(state, args):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    impulse, _, _ = normal(state, args)
    point = impulse[..., None] * args['frame'][..., 0, :]
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
