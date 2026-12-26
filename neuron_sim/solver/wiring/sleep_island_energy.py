"""sleep_island_energy in place of the speed test of the island sleep decision of the sleep advance.

With ``Sleep(decision="island_energy", energy=SleepEnergyLimits(...))`` an island counts as quiet when
sleep_island_energy finds its kinetic energy per unit mass at or below ``activity_threshold`` and the
largest of its bodies' at or below ``max_activity_threshold``, instead of every body being below the
linear and angular speed thresholds. The islands are those the advance has just built
(sleep_bridge). Masses are 1 / inv_mass; the principal moments are the inverses of the diagonal of
the inverse inertia in body axes (the bodies' xquat), exact when the body axes are principal. The
rest of the decision is island_sleep_update unchanged: a body of a non-quiet island is passed to it
as woken, and its speed limits are set beyond any finite speed.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math


def step(data, graph, dynamic, velocity, dt, *, activity_threshold, max_activity_threshold, sleep_duration):
    """Decision hook of the sleep step: island_sleep_update's result with the energy test, no state."""
    mass = np.divide(1, data.inv_mass, out=np.zeros_like(data.inv_mass), where=data.inv_mass > 0)
    rotation = _math.quat_to_mat(data.xquat)
    local = rotation.swapaxes(-1, -2) @ data.inv_inertia @ rotation
    diagonal = np.diagonal(local, axis1=-2, axis2=-1)
    moments = np.divide(1, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)
    energy = ops.reference('sleep_island_energy')(
        graph.body_island, mass, velocity[..., :3].copy(), velocity[..., 3:].copy(), moments, data.xquat,
        activity_threshold, max_activity_threshold, kinematic=~dynamic)
    labels = graph.body_island
    quiet = np.take_along_axis(energy.candidate, np.maximum(labels, 0), axis=1) & (labels >= 0)
    limit = np.finfo(data.dtype).max
    result = ops.reference('island_sleep_update')(
        labels, dynamic, velocity[..., :3], velocity[..., 3:], limit, limit, sleep_duration, dt, data.quiet_time,
        data.sleeping, graph.wake | (dynamic & ~quiet), data.edges[:, :0], data.valid[:, :0], data.flags)
    return result, {}
