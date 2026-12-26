"""pgs_normal_patch then pgs_patch in place of pgs_rigid_step: patch normals, then patch friction.

The patches are those of pgs_normal_patch (contacts of one geom pair). All contacts of a patch share
one friction ball of radius mu times their summed normal impulse; mu is the sliding friction of the
patch's first contact. No warm start: the contact history is written empty every step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs
from neuron_sim.solver.wiring import pgs_normal_patch


def step(state, args):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    valid, frame = args['valid'], args['frame']
    load, velocity, patch = pgs_normal_patch.normal(state, args)
    jac, response = _pgs.contact_rows(args)
    first = np.zeros((len(patch), patch.max(initial=-1) + 1), dtype=frame.dtype)
    env, slot = np.nonzero(patch >= 0)
    for index in range(len(env) - 1, -1, -1):
        first[env[index], patch[env[index], slot[index]]] = args['friction'][env[index], slot[index], 0]
    tangent, _, _ = ops.reference('pgs_patch')(velocity, jac[:, :, 1:], response[:, :, 1:], valid, patch, load,
                                               first, args['iterations'])
    local = np.concatenate((load[..., None], tangent), axis=-1)
    point = np.einsum('eci,ecij->ecj', local, frame)
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
