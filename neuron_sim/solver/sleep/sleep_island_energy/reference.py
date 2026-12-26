"""Kinetic activity of already assembled rigid-body sleep islands."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class SleepEnergy(NamedTuple):
    translational: np.ndarray
    rotational: np.ndarray
    island_mass: np.ndarray
    island_energy: np.ndarray
    activity: np.ndarray
    max_activity: np.ndarray
    candidate: np.ndarray


def run(body_island, mass, velocity, omega, inertia, xquat, activity_threshold,
        max_activity_threshold=np.inf, kinematic=False) -> SleepEnergy:
    """Evaluate the current labels without changing connectivity or sleep history.

    Labels (nenv, nbody) index nbody island slots per environment. Unassigned
    (-1), kinematic and zero-mass bodies contribute nothing. Velocity is at
    the COM; both velocities are world xyz. Unit wxyz xquat maps principal
    axes to world. Mass, kinematic and principal moments broadcast over bodies
    and environments, with a trailing xyz axis for moments.

    The first two outputs are per body, the rest per island. A nonempty
    island qualifies if sum(E)/sum(m) and max(E/m) are both at or below
    their scalar or per-environment limits. Infinity disables a limit.
    Empty slots return zeros and False.
    """
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed integer (nenv, nbody) labels')
    batch = body_island.shape
    nenv, nbody = batch
    if np.any((body_island < -1) | (body_island >= nbody)):
        raise ValueError('island index out of range')
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (omega, inertia, mass, xquat)):
        raise ValueError('expected matching float32 or float64 body arrays')
    if velocity.shape != batch + (3,) or omega.shape != velocity.shape or xquat.shape != batch + (4,):
        raise ValueError('expected world xyz velocities and wxyz orientations')
    mass = np.broadcast_to(mass, batch)
    inertia = np.broadcast_to(inertia, velocity.shape)
    kinematic = np.broadcast_to(kinematic, batch)
    if kinematic.dtype != np.bool_ or np.any(mass < 0):
        raise ValueError('expected boolean kinematic mask and nonnegative mass')

    dynamic = (body_island >= 0) & ~kinematic & (mass > 0)
    linear = velocity[dynamic]
    spin = _math.rotate(omega[dynamic], _math.quat_inv(xquat[dynamic]))
    weights = mass[dynamic]
    translational = np.zeros(batch, dtype)
    rotational = np.zeros(batch, dtype)
    translational[dynamic] = 0.5 * weights * _math._dot(linear, linear)
    rotational[dynamic] = 0.5 * _math._dot(spin, inertia[dynamic] * spin)
    energy = translational[dynamic] + rotational[dynamic]

    slots = (np.nonzero(dynamic)[0], body_island[dynamic])
    island_mass = np.zeros(batch, dtype)
    island_energy = np.zeros(batch, dtype)
    max_activity = np.zeros(batch, dtype)
    np.add.at(island_mass, slots, weights)
    np.add.at(island_energy, slots, energy)
    np.maximum.at(max_activity, slots, energy / weights)
    occupied = island_mass > 0
    activity = np.divide(island_energy, island_mass, out=np.zeros(batch, dtype), where=occupied)
    mean_limit = np.broadcast_to(np.asarray(activity_threshold, dtype), (nenv,))
    peak_limit = np.broadcast_to(np.asarray(max_activity_threshold, dtype), (nenv,))
    candidate = occupied & (activity <= mean_limit[:, None]) & (max_activity <= peak_limit[:, None])
    return SleepEnergy(translational, rotational, island_mass, island_energy, activity, max_activity, candidate)
