"""pgs_anisotropic in place of pgs_rigid_step: the contact part of the PGS solve with anisotropic friction.

The material axis of each contact is its first frame tangent; the two coefficients are the contact's
two sliding frictions. Twist and rolling rows are not solved. The history keeps the three point
impulses in the first three columns of ``pgs_contact_impulse``.
"""

import numpy as np

from neuron_sim import ops


def step(state, args):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    data = state.data
    valid, frame = args['valid'], args['frame']
    friction = np.where((valid & (data.contact_dim > 1))[..., None], data.contact_friction[..., :2], 0)
    history = args['history']
    if history is not None:
        history = history._replace(impulse=history.impulse[..., :3])
    result = ops.reference('pgs_anisotropic')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], frame[..., 0, :],
        frame[..., 1, :], args['contact_id'], valid, friction, args['iterations'], history)
    cache = result.history
    impulse = np.zeros((*cache.impulse.shape[:-1], 6), dtype=cache.impulse.dtype)
    impulse[..., :3] = cache.impulse
    point = np.einsum('eci,ecij->ecj', result.impulse, cache.frame)
    return point, np.zeros_like(point), cache._replace(impulse=impulse)
