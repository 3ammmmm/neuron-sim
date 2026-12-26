"""External excitation of precomputed sleep islands."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math

SINGLE = 1
ACCUMULATED = 2


class History(NamedTuple):
    members: np.ndarray
    activity: np.ndarray


class Excitation(NamedTuple):
    delta_qvel: np.ndarray
    island_load: np.ndarray
    reason: np.ndarray
    wake: np.ndarray
    history: History


def _inherit(members, history, dtype):
    shape = members.shape[:2]
    if history is None:
        return np.zeros(shape, dtype=dtype)
    old, activity = history
    if old.shape != members.shape or old.dtype != np.bool_ or activity.shape != shape or activity.dtype != dtype:
        raise ValueError('expected matching island history')
    if np.any(old.sum(axis=1) > 1) or not np.isfinite(activity).all() or np.any(activity < 0):
        raise ValueError('invalid island history')
    if not members.size:
        return np.zeros(shape, dtype=dtype)
    env = np.arange(shape[0])[:, None]
    first = members.argmax(axis=2)
    previous = old.argmax(axis=1)[env, first]
    same = (old[env, previous] == members).all(axis=2)
    return np.where(same, activity[env, previous], 0)


def run(members, asleep, fixed, xpos, point, xfrc_applied, inv_mass, inv_inertia, dt, *,
        decay, single_limit, accumulated_limit, history=None) -> Excitation:
    """Estimate world linear/angular velocity changes without integrating.

    members[env, island, body] comes from sleep_island_remap. Body columns
    are persistent; only identical dynamic sets retain history across slot
    changes. Pass the returned history to the next call, None on reset.
    xpos is COM, point is the force application point, and xfrc_applied is
    force followed by free torque. Inverse inertia is a world 3x3 matrix.

    Sum six-vector norms per island. For nonempty all-sleeping islands,
    compare this load and decay * old + load to their inclusive limits.
    Island reason bits can coincide. Wake all dynamic members and clear
    activity on either hit; active and empty islands always clear it.
    """
    if members.ndim != 3 or members.dtype != np.bool_ or np.any(members.sum(axis=1) > 1):
        raise ValueError('expected disjoint boolean island membership')
    shape = members.shape[::2]
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in (asleep, fixed)):
        raise ValueError('expected boolean body masks')
    dtype = xpos.dtype
    fields = ((xpos, (3,)), (point, (3,)), (xfrc_applied, (6,)), (inv_mass, ()), (inv_inertia, (3, 3)))
    if dtype not in (np.float32, np.float64) or any(
        field.shape != shape + tail or field.dtype != dtype for field, tail in fields
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    params = np.asarray([dt, decay, single_limit, accumulated_limit], dtype=dtype)
    if params.shape != (4,) or not np.isfinite(params).all():
        raise ValueError('expected finite scalar parameters')
    dt, decay, single_limit, accumulated_limit = params
    if dt <= 0 or not 0 <= decay <= 1 or min(single_limit, accumulated_limit) <= 0:
        raise ValueError('expected positive step and limits, decay in [0, 1]')

    dynamic = ~fixed
    wrench = xfrc_applied[dynamic]
    force = wrench[:, :3]
    torque = wrench[:, 3:] + np.cross(point[dynamic] - xpos[dynamic], force)
    delta = np.zeros_like(xfrc_applied)
    delta[dynamic, :3] = dt * (inv_mass[dynamic, None] * force)
    delta[dynamic, 3:] = dt * np.einsum('bij,bj->bi', inv_inertia[dynamic], torque)

    current = members & dynamic[:, None, :]
    load = np.sum(np.where(current, _math.norm(delta)[:, None, :], 0), axis=2)
    eligible = current.any(axis=2) & ~(current & ~asleep[:, None, :]).any(axis=2)
    total = decay * _inherit(current, history, dtype) + load
    reason = np.zeros(load.shape, dtype=np.uint8)
    reason[eligible & (load >= single_limit)] |= SINGLE
    reason[eligible & (total >= accumulated_limit)] |= ACCUMULATED
    wake = (current & (reason != 0)[..., None]).any(axis=1)
    activity = np.where(eligible & (reason == 0), total, 0)
    return Excitation(delta, load, reason, wake, History(current, activity))
