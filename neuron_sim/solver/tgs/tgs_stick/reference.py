"""Transport and release tangential TGS contact anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


class StickHistory(NamedTuple):
    contact_id: np.ndarray
    valid: np.ndarray
    tangent: np.ndarray
    offset: np.ndarray


class StickStep(NamedTuple):
    source: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    sliding: np.ndarray
    history: StickHistory


def _transport(contact_id, live, tangent, history):
    source = np.full(live.shape, -1, dtype=np.intp)
    offset = np.zeros((*live.shape, 2), dtype=tangent.dtype)
    if history is None or not history.valid.shape[1]:
        return source, offset

    available = history.valid.copy()
    for slot in range(live.shape[1]):
        match = available & live[:, slot, None] & (history.contact_id == contact_id[:, slot, None])
        source[:, slot] = np.where(match.any(axis=1), match.argmax(axis=1), -1)
        available &= ~match

    env, slot = np.nonzero(source >= 0)
    old = (env, source[env, slot])
    world = np.einsum('ni,nij->nj', history.offset[old], history.tangent[old])
    offset[env, slot] = np.einsum('nij,nj->ni', tangent[env, slot], world)
    return source, offset


def tgs_stick(contact_id, valid, tangent, velocity, response, old_impulse, normal_impulse,
              friction, timestep, history=None) -> StickStep:
    """Advance once per substep, not once per solver iteration.

    Per (env, slot): integer contact ID, boolean valid, orthonormal world
    tangent rows (2,3), world point velocity of side 1 minus 0 (3,),
    symmetric response (2,2), and accumulated impulse (2,) already included
    in velocity. Nonnegative normal load and friction broadcast to slots.
    All floating arrays share float32 or float64 precision.

    First responding occurrences of an ID match within one environment.
    Integrate the supplied velocity over timestep and request cancellation
    of the resulting offset in one timestep. Only uncut trials with positive
    radius retain anchors (history.valid). A zero radius releases the impulse
    and counts as sliding. Invalid slots clear everything; non-SPD slots
    preserve impulse but drop history. Replace history after every call.
    """
    duration = np.asarray(timestep, dtype=tangent.dtype)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')

    matrix = np.where(valid[..., None, None], response, 0)
    first, cross, second = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]
    determinant = first * second - cross * cross
    live = valid & (first > 0) & (determinant > 0)
    source, offset = _transport(contact_id, live, tangent, history)
    speed = np.zeros_like(offset)
    speed[live] = np.einsum('nij,nj->ni', tangent[live], velocity[live])
    offset += duration * speed
    target = -offset / duration

    residual = target - speed
    adjugate = np.stack((second, -cross, -cross, first), axis=-1).reshape(matrix.shape)
    correction = np.zeros_like(offset)
    correction[live] = np.einsum('nij,nj->ni', adjugate[live], residual[live]) / determinant[live, None]
    previous = np.where(valid[..., None], old_impulse, 0)
    trial = previous + correction
    normal = np.where(live, np.asarray(normal_impulse, dtype=tangent.dtype), 0)
    coefficient = np.where(live, np.asarray(friction, dtype=tangent.dtype), 0)
    radius = normal * coefficient
    projected = friction_disk_projection(normal, coefficient, trial, live)
    impulse = np.where(live[..., None], projected, previous)
    sticking = live & (radius > 0) & (np.hypot(trial[..., 0], trial[..., 1]) <= radius)
    cache = StickHistory(np.where(sticking, contact_id, 0), sticking,
                         np.where(sticking[..., None, None], tangent, 0), np.where(sticking[..., None], offset, 0))
    return StickStep(source, target, impulse, impulse - previous, live & ~sticking, cache)
