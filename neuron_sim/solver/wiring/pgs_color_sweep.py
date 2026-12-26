"""pgs_color_sweep in place of pgs_rigid_step: graph-colored contact PGS from zero impulse.

Sliding friction only (no twist or rolling rows) and no warm start: the contact history is written
empty every step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs


def step(state, args):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    frame = args['frame']
    result = ops.reference('pgs_color_sweep')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], frame,
        args['valid'], args['friction'][..., 0], args['iterations'])
    point = np.einsum('eci,ecij->ecj', result.impulse, frame)
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
