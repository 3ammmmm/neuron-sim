"""Pose and velocity of selected bodies in the frame of a reference body, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import body_motion


def run(sim, device, xpos, xquat, reference_ids, target_ids, linvel=None, angvel=None):
    """Targets ``[S]`` or ``[nenv, S]`` (``-1`` pads) seen from ``reference_ids`` (scalar or ``[nenv]``,
    ``-1`` is the world), at the current ``xpos`` and ``xquat``.

    ``linvel`` and ``angvel`` ``[nenv, nbody, 3]``, world velocities at the body origins, come from the
    current state through ``view_material_points`` when not given. Returns ``RelativeBodyView``.
    """
    nenv, dtype = xpos.shape[0], xpos.dtype
    if linvel is None or angvel is None:
        origin_velocity, spin = body_motion(sim, device)
        linvel = origin_velocity if linvel is None else linvel
        angvel = spin if angvel is None else angvel
    references = np.ascontiguousarray(np.broadcast_to(np.asarray(reference_ids), (nenv,)))
    targets = np.asarray(target_ids)
    targets = np.ascontiguousarray(np.broadcast_to(targets, (nenv, targets.shape[-1])))
    return ops.run("relative_body_view", xpos, xquat, np.asarray(linvel, dtype), np.asarray(angvel, dtype),
                   references, targets, device=device)
