"""Directed load paths through existing contact slots, without collision queries."""

from typing import NamedTuple

import numpy as np


class SupportHistory(NamedTuple):
    contact_id: np.ndarray
    edges: np.ndarray
    valid: np.ndarray


class SupportLoss(NamedTuple):
    removed: np.ndarray
    supported: np.ndarray
    lost: np.ndarray
    wake: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray
    history: SupportHistory


def _check_slots(contact_id, edges, valid, nenv, nbody):
    if (valid.ndim != 2 or valid.shape[0] != nenv or valid.dtype != np.bool_
            or edges.shape != valid.shape + (2,) or edges.dtype.kind != 'i'
            or contact_id.shape != valid.shape or contact_id.dtype.kind != 'i'):
        raise ValueError('expected signed contact IDs, body pairs and boolean slot mask')
    pairs = edges[valid]
    if np.any((pairs < 0) | (pairs >= nbody)) or np.any(contact_id[valid] < 0):
        raise ValueError('invalid active endpoint or contact ID')
    ids = np.sort(np.where(valid, contact_id, -1), axis=1)
    if np.any((ids[:, 1:] >= 0) & (ids[:, 1:] == ids[:, :-1])):
        raise ValueError('duplicate active contact ID')


def _supported(fixed, history):
    env, slot = np.nonzero(history.valid)
    base, load = history.edges[env, slot].T
    reached = fixed.copy()
    for _ in range(fixed.shape[1] - 1):
        np.logical_or.at(reached, (env, load), reached[env, base])
    return reached & ~fixed


def _removed(previous, current):
    """Stable sorting puts a surviving ID immediately after its old slot."""
    ids = np.concatenate((np.where(previous.valid, previous.contact_id, -1), current.contact_id), axis=1)
    edges = np.concatenate((previous.edges, current.edges), axis=1)
    order = np.argsort(ids, axis=1, kind='stable')
    env = np.arange(ids.shape[0])[:, None]
    left, right = order[:, :-1], order[:, 1:]
    retained = np.zeros(ids.shape, bool)
    retained[env, left] = (ids[env, left] == ids[env, right]) & np.all(edges[env, left] == edges[env, right], axis=-1)
    return previous.valid & ~retained[:, :previous.valid.shape[1]]


def run(fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
        previous=None, *, min_alignment=0., min_force=0.) -> SupportLoss:
    """Compare two complete frames before changing any sleep bits.

    Body columns (env, body) and fixed roots persist across frames. Contact
    IDs (env, slot) are unique per environment, independent of slot order.
    Unit world normal points from body[..., 0] to body[..., 1]; up (env, 3)
    is the unit bearing direction. Positive compression and absolute normal
    projection must strictly exceed their scalar cutoffs. History stores
    (base, load) pairs, including ungrounded links, padded with -1.

    removed indexes previous slots by identity AND directed pair. A body
    loses support only if its last path from a fixed root disappears. Awake
    bodies can transmit loads but only sleepers wake and reset their timer.
    With no previous frame, establish a baseline without waking anyone.
    """
    if fixed.ndim != 2 or fixed.dtype != np.bool_ or asleep.shape != fixed.shape or asleep.dtype != np.bool_:
        raise ValueError('expected boolean fixed and asleep body masks')
    nenv, nbody = fixed.shape
    _check_slots(contact_id, body, valid, nenv, nbody)
    dtype = quiet_time.dtype
    fields = ((quiet_time, fixed.shape), (normal, valid.shape + (3,)),
              (normal_force, valid.shape), (up, (nenv, 3)))
    if dtype not in (np.float32, np.float64) or any(
            field.shape != shape or field.dtype != dtype for field, shape in fields):
        raise ValueError('expected matching float32 or float64 body timers, normals, forces and up vectors')
    limits = np.asarray([min_alignment, min_force], dtype=dtype)
    if limits.shape != (2,) or not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError('expected finite nonnegative scalar cutoffs')

    env, slot = np.nonzero(valid)
    projection = np.sum(normal[env, slot] * up[env], axis=-1)
    pairs = body[env, slot]
    directed = np.where((projection > 0)[:, None], pairs, pairs[:, ::-1])
    base, load = directed.T
    bearing = ((np.abs(projection) > limits[0]) & (normal_force[env, slot] > limits[1])
               & (base != load) & ~fixed[env, load])
    active = np.zeros_like(valid)
    active[env, slot] = bearing
    edges = np.full_like(body, -1)
    edges[active] = directed[bearing]
    history = SupportHistory(np.where(active, contact_id, -1), edges, active)
    supported = _supported(fixed, history)
    if previous is None:
        removed = np.zeros_like(valid)
        lost = np.zeros_like(fixed)
    else:
        _check_slots(*previous, nenv, nbody)
        removed = _removed(previous, history)
        lost = _supported(fixed, previous) & ~supported
    wake = lost & asleep
    return SupportLoss(removed, supported, lost, wake, asleep & ~wake, np.where(wake, 0, quiet_time), history)
