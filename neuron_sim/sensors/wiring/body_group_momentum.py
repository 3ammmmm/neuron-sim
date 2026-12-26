"""Mass, centre of mass and momentum of body groups of the current state, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import body_motion, body_records


def run(sim, device, xipos, ximat, body_mass, body_inertia, membership, linvel=None, angvel=None):
    """Groups ``membership`` ``[G, nbody]`` or ``[nenv, G, nbody]`` (bool) of the current bodies.

    Positions are ``xipos``; ``ximat`` gives the axes of the model's diagonal central inertia, which
    becomes the full tensor ``[nbody, 3, 3]`` in those axes. When the step uses per-environment body
    records (``ns.rigid.Options(body_override=...)`` or ``ns.randomize`` body ranges), each environment's
    record mass and central inertia (body axes, turned by ``xmat``) replace ``body_mass`` and
    ``body_inertia``, as the step itself uses them; ``xipos`` is then the record centre of mass.
    ``linvel`` (world velocity of each body's centre of mass) and ``angvel`` (world angular velocity),
    ``[nenv, nbody, 3]``, come from the current state through ``view_material_points`` when not given,
    taken at the record centre of mass when there are records. Returns mass, com, linmom, linvel, angmom
    and valid by environment and group.
    """
    dtype = xipos.dtype
    found = body_records(sim)
    if linvel is None or angvel is None:
        com_velocity, spin = body_motion(sim, device, at="com", ipos=None if found is None else found[1])
        linvel = com_velocity if linvel is None else linvel
        angvel = spin if angvel is None else angvel
    if found is None:
        mass, axes = body_mass, ximat
        inertia = np.zeros((*body_inertia.shape, 3), dtype)
        inertia[:, (0, 1, 2), (0, 1, 2)] = body_inertia
    else:
        mass, _, inertia = found
        nenv, nbody = xipos.shape[:2]
        axes = np.ascontiguousarray(sim.read("xmat")["xmat"].reshape(nenv, nbody, 3, 3), dtype=dtype)
    return ops.run("body_group_momentum", np.asarray(mass, dtype), np.ascontiguousarray(inertia, dtype=dtype),
                   xipos, axes, np.asarray(linvel, dtype), np.asarray(angvel, dtype), np.asarray(membership, bool),
                   device=device)
