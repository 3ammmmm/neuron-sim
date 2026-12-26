"""Continuous target coordinates across batched reference-frame handovers."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class HandoverState(NamedTuple):
    anchor: np.ndarray
    compensation: np.ndarray
    world_to_view: np.ndarray
    relative: np.ndarray
    bridges: np.ndarray
    known: np.ndarray


class HandoverResult(NamedTuple):
    source: np.ndarray
    valid: np.ndarray
    compensation: np.ndarray
    relative: np.ndarray
    state: HandoverState


def _compose(left, right):
    pos = left[..., :3] + _math.rotate(right[..., :3], left[..., 3:])
    quat = _math.normalize(_math.quat_mul(left[..., 3:], right[..., 3:]))
    return np.concatenate((pos, quat), axis=-1)


def _inverse(pose):
    quat = _math.quat_inv(pose[..., 3:])
    return np.concatenate((-_math.rotate(pose[..., :3], quat), quat), axis=-1)


def view_frame_handover(frames, target, valid, priority, *, state=None, reset_ids=()):
    """Advance one synchronized sample; pass result.state to the next call.

    World poses frames[E,C,7] and target[E,7] use xyz and unit wxyz.
    valid[E,C] marks observed frames. priority[C] or [E,C] lists source
    IDs best first. Compensation maps source coordinates to view coordinates.
    On a switch use the latest simultaneous old/new observation, including
    this sample. Without overlap keep the last world-to-view transform.
    An outage reports -1 and holds the last output (initially identity).
    Reset clears selected histories before selection, including during outages.
    """
    frames, target = np.asarray(frames), np.asarray(target)
    valid, priority = np.asarray(valid), np.asarray(priority)
    if frames.ndim != 3 or frames.shape[-1] != 7 or frames.shape[1] == 0:
        raise ValueError('expected frames[E,C,7] with C > 0')
    nenv, count = frames.shape[:2]
    dtype = frames.dtype
    if dtype not in (np.float32, np.float64) or target.dtype != dtype or target.shape != (nenv, 7):
        raise ValueError('expected target[E,7] and frames in the same float32 or float64 precision')
    if valid.shape != (nenv, count) or valid.dtype != np.bool_:
        raise ValueError('expected boolean valid[E,C]')
    if priority.shape not in ((count,), valid.shape) or priority.dtype.kind not in 'iu' or not np.all(
        np.sort(priority, axis=-1) == np.arange(count)
    ):
        raise ValueError('priority must permute the frame IDs')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be a vector of integers')
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError('reset_ids outside batch')

    identity = np.array([0, 0, 0, 1, 0, 0, 0], dtype=dtype)
    if state is None:
        state = HandoverState(np.full(nenv, -1), *(np.tile(identity, (nenv, 1)) for _ in range(3)),
                              np.tile(identity, (nenv, count, 1)), np.zeros_like(valid))
    if state.known.shape != valid.shape or state.compensation.dtype != dtype:
        raise ValueError('state batch, candidate count and precision must match')
    anchor, compensation, world, relative, bridges, known = (field.copy() for field in state)
    reset = ids.astype(np.intp)
    anchor[reset] = -1
    compensation[reset] = world[reset] = relative[reset] = bridges[reset] = identity
    known[reset] = False

    rows = np.arange(nenv)
    order = np.broadcast_to(priority, valid.shape).astype(np.intp, copy=False)
    active = valid.any(axis=1)
    first = np.argmax(valid[rows[:, None], order], axis=1)
    source = np.where(active, order[rows, first], -1)
    changed = active & (anchor >= 0) & (source != anchor)
    overlap = changed & valid[rows, anchor]
    world[overlap] = _compose(compensation[overlap], _inverse(frames[overlap, anchor[overlap]]))
    cached = changed & ~overlap & known[rows, source]
    compensation[cached] = bridges[cached, source[cached]]
    rebase = changed & ~cached
    compensation[rebase] = _compose(world[rebase], frames[rebase, source[rebase]])
    known[changed] = False

    anchor[active] = source[active]
    moving = active & ~rebase
    world[moving] = _compose(compensation[moving], _inverse(frames[moving, source[moving]]))
    observed = valid & (np.arange(count) != source[:, None])
    env, slot = np.nonzero(observed)
    bridges[env, slot] = _compose(world[env], frames[env, slot])
    known |= observed
    current = _compose(world[active], target[active])
    flip = np.sum(current[:, 3:] * relative[active, 3:], axis=1) < 0
    current[flip, 3:] *= -1
    relative[active] = current
    updated = HandoverState(anchor, compensation, world, relative, bridges, known)
    return HandoverResult(source, active, compensation, relative, updated)
