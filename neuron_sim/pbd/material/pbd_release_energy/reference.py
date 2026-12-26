"""One-shot tensile energy settlement on a distance frame's slot layout."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, _bindings


class ReleaseEnergy(NamedTuple):
    velocity: np.ndarray
    stored: np.ndarray
    returned: np.ndarray
    dissipated: np.ndarray
    impulse: np.ndarray
    released: np.ndarray
    constraint_valid: np.ndarray
    history: FrameHistory


def pbd_release_energy(position, velocity, inv_mass, valid, constraint_valid, history: FrameHistory,
                       release, return_fraction, *, released=None, reset=None) -> ReleaseEnergy:
    """Settle requested (E,C) links in increasing slot order, without advancing time.

    Use the current frame's geometry parameters even for unsolved links.
    Pass the original enable mask and carry released in the same slot layout;
    use the output constraint_valid and history for the next XPBD solve.
    Reset (E,) forgets releases and warm starts before processing new events.
    Fixed particles are stationary for work and keep their input velocity bits.
    Slack links detach without energy; immobile links dissipate all energy.
    Zero return does not reflect approaching particles.
    """
    dtype = position.dtype
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_):
        raise ValueError('expected (E,P,3) particle vectors and (E,P) weights and boolean validity')
    pairs = history.endpoints
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or np.any(pairs < 0) or np.any(pairs >= position.shape[1])):
        raise ValueError('expected in-range integer endpoint pairs')
    shape = (len(position), len(pairs))
    if released is None:
        released = np.zeros(shape, bool)
    if reset is None:
        reset = np.zeros(len(position), bool)
    if reset.shape != (len(position),) or reset.dtype != np.bool_:
        raise ValueError('expected (E,) boolean reset')
    for mask in (constraint_valid, history.valid, release, released):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError('expected (E,C) boolean masks')
    if history.constraint_id.shape != shape or history.constraint_id.dtype.kind not in 'iu':
        raise ValueError('expected (E,C) integer constraint IDs')
    fields = (history.rest_length, history.compliance, history.multiplier, return_fraction)
    if any(field.shape != shape for field in fields):
        raise ValueError('expected (E,C) material, multiplier and return fraction')
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (*fields, velocity, inv_mass)):
        raise TypeError('expected matching float32 or float64 arrays')
    if not np.all(np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)):
        raise ValueError('expected finite nonnegative inverse mass')
    active = constraint_valid & valid[:, pairs].all(axis=-1)
    _bindings(history.constraint_id, active)
    consumed = released & ~reset[:, None]
    event = active & release & ~consumed
    rest, soft, fraction = history.rest_length[event], history.compliance[event], return_fraction[event]
    if (not np.all(np.isfinite(rest) & (rest >= 0)) or not np.all(np.isfinite(soft) & (soft > 0))
            or not np.all((fraction >= 0) & (fraction <= 1))):
        raise ValueError('release requires nonnegative rest length, positive compliance and fraction in [0,1]')

    result = velocity.copy()
    stored = np.zeros(shape, dtype)
    returned = np.zeros_like(stored)
    impulse = np.zeros_like(stored)
    for slot, (left, right) in enumerate(pairs):
        rows = np.flatnonzero(event[:, slot])
        delta = position[rows, right] - position[rows, left]
        length = np.hypot.reduce(delta, axis=1)
        stretch = np.maximum(length - history.rest_length[rows, slot], 0)
        energy = 0.5 * stretch * stretch / history.compliance[rows, slot]
        stored[rows, slot] = energy
        weight = inv_mass[rows, left] + inv_mass[rows, right]
        work = energy * return_fraction[rows, slot]
        solve = (work > 0) & (weight > 0) & (length > 0)
        rows, weight, work = rows[solve], weight[solve], work[solve]
        returned[rows, slot] = work
        axis = delta[solve] / length[solve, None]
        relative = (np.where(inv_mass[rows, right, None] > 0, result[rows, right], 0)
                    - np.where(inv_mass[rows, left, None] > 0, result[rows, left], 0))
        speed = np.sum(relative * axis, axis=1)
        final = np.hypot(speed, np.sqrt(2 * weight * work))
        magnitude = (final - speed) / weight
        separating = speed > 0
        magnitude[separating] = 2 * work[separating] / (final[separating] + speed[separating])
        impulse[rows, slot] = magnitude
        for node, sign in ((left, -1), (right, 1)):
            moving = inv_mass[rows, node] > 0
            env = rows[moving]
            result[env, node] += (sign * inv_mass[env, node] * magnitude[moving])[:, None] * axis[moving]

    consumed |= event
    keep = history.valid & ~consumed & ~reset[:, None]
    snapshot = history._replace(valid=keep, multiplier=np.where(keep, history.multiplier, 0))
    return ReleaseEnergy(result, stored, returned, stored - returned, impulse, consumed,
                         constraint_valid & ~consumed, snapshot)
