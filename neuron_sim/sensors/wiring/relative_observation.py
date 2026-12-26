"""One body per environment seen from a per-environment reference body, packed as an observation, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import body_motion


def run(sim, device, xpos, xquat, ref_id, body_id, body_valid=None, reset_ids=(), linvel=None, angvel=None):
    """``body_id`` seen from ``ref_id`` (``-1`` is the world), scalars or ``[nenv]``, at the current pose.

    ``body_valid`` ``[nenv, nbody]`` marks missing bodies and ``reset_ids`` invalidates rows for this
    frame. ``linvel`` and ``angvel`` ``[nenv, nbody, 3]``, world velocities at the body origins, come
    from the current state through ``view_material_points`` when not given. Returns
    ``RelativeObservation`` (pos, quat, linvel, angvel, valid and obs ``[nenv, 13]``).
    """
    nenv, dtype = xpos.shape[0], xpos.dtype
    if linvel is None or angvel is None:
        origin_velocity, spin = body_motion(sim, device)
        linvel = origin_velocity if linvel is None else linvel
        angvel = spin if angvel is None else angvel
    ids = [np.ascontiguousarray(np.broadcast_to(np.asarray(value), (nenv,))) for value in (ref_id, body_id)]
    return ops.run("relative_observation", xpos, xquat, np.asarray(linvel, dtype), np.asarray(angvel, dtype), *ids,
                   body_valid=body_valid, reset_ids=reset_ids, device=device)
