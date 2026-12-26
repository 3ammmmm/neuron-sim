"""Kinetic energy of body sets of the current state split into translation, best-fit rotation and internal motion,
for ``sim.query``."""

from collections.abc import Mapping

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import body_motion, body_records


def run(sim, device, xipos, ximat, body_mass, body_inertia, membership, dynamic=None, velocity=None, omega=None):
    """Sets ``membership`` ``[S, nbody]`` or ``[nenv, S, nbody]`` (bool) of the current bodies.

    The model's diagonal central inertia, in the axes ``ximat``, becomes the world tensor about each
    centre of mass. When the step uses per-environment body records (``ns.rigid.Options(body_override=...)``
    or ``ns.randomize`` body ranges), each environment's record mass replaces ``body_mass`` and its record
    central inertia (body axes) turned by ``xmat`` gives the world tensor, as the step itself uses them;
    ``xipos`` is then the record centre of mass. ``dynamic`` ``[nbody]`` or ``[nenv, nbody]`` defaults to the
    bodies that move (not welded to the world). ``velocity`` (world velocity of each centre of mass) and
    ``omega`` (world angular velocity), ``[nenv, nbody, 3]``, come from the current state through
    ``view_material_points`` when not given, taken at the record centre of mass when there are records.
    Returns ``KineticPartition`` on every device.
    """
    nenv, nbody, _ = xipos.shape
    dtype = xipos.dtype
    found = body_records(sim)
    if velocity is None or omega is None:
        com_velocity, spin = body_motion(sim, device, at="com", ipos=None if found is None else found[1])
        velocity = com_velocity if velocity is None else velocity
        omega = spin if omega is None else omega
    if dynamic is None:
        bodies = sim._model
        dynamic = bodies.body_dofnum[bodies.body_weldid] != 0
    if found is None:
        mass = body_mass
        inertia = (ximat * np.asarray(body_inertia, dtype)[None, :, None]) @ ximat.swapaxes(-1, -2)
    else:
        mass, _, local = found
        axes = np.asarray(sim.read("xmat")["xmat"], dtype).reshape(nenv, nbody, 3, 3)
        inertia = axes @ local @ axes.swapaxes(-1, -2)
    inertia = np.ascontiguousarray(inertia, dtype=dtype)
    membership = np.asarray(membership, bool)
    if membership.ndim == 2:
        membership = np.broadcast_to(membership, (nenv, *membership.shape))
    result = ops.run("view_kinetic_partition", xipos, np.asarray(velocity, dtype), np.asarray(omega, dtype),
                     np.asarray(mass, dtype), inertia, np.ascontiguousarray(membership),
                     np.asarray(dynamic, bool), device=device)
    if isinstance(result, Mapping):
        result = ops.locate("view_kinetic_partition", "reference").KineticPartition(**result)
    return result
