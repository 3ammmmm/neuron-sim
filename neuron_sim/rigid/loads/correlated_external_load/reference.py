"""Time-correlated scalar disturbances along world or body-fixed directions."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class LoadHistory(NamedTuple):
    common: np.ndarray
    independent: np.ndarray


def correlated_external_load(common_sample, independent_sample, dt, tau, group_id, coefficient,
                             scale, body_id, direction, local_pos, local, xpos, xquat, xipos,
                             history=None, *, valid=None, reset_ids=()):
    """Return this frame's (E,B,6) xfrc_applied contribution and new LoadHistory.

    Standardized samples and states are (E,G) per group and (E,N) per slot.
    For each valid row, reset first, then advance both states with retention
    exp(-dt/tau) and unit stationary variance. dt and tau are (E,); zero dt
    holds state, zero tau at positive dt selects fresh samples. Invalid rows
    ignore even resets, hold history and produce no load.

    Slot fields (E,N) specify group, signed common weight c in [-1,1], scale,
    target and boolean local direction flag. Multiply direction (E,N,3) by
    scale * (c * common + sqrt(1-c²) * independent). local_pos (E,N,3) is
    always relative to the body origin. Poses use unit wxyz quaternions.
    Sum world forces then moments about xipos. Zero scale, world body 0 and
    out-of-range targets emit nothing but do not stop the random processes.
    """
    dtype = common_sample.dtype
    if common_sample.ndim != 2 or independent_sample.ndim != 2 or xpos.ndim != 3:
        raise ValueError("expected batched sample tables and body positions")
    nenv, ngroup = common_sample.shape
    nbody = xpos.shape[1]
    slots = (nenv, independent_sample.shape[1])
    poses = (nenv, nbody, 3)
    if dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 samples")
    if history is None:
        history = LoadHistory(np.zeros_like(common_sample), np.zeros_like(independent_sample))
    for field, shape in ((dt, (nenv,)), (tau, (nenv,)), (history.common, common_sample.shape),
                         (history.independent, slots), (independent_sample, slots), (coefficient, slots),
                         (scale, slots), (direction, slots + (3,)), (local_pos, slots + (3,)),
                         (xpos, poses), (xipos, poses), (xquat, (nenv, nbody, 4))):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError("inconsistent shape or precision")
    if any(field.shape != slots or field.dtype.kind not in 'iu' for field in (body_id, group_id)):
        raise ValueError("expected integer body and group tables")
    valid = np.ones(nenv, dtype=bool) if valid is None else np.asarray(valid)
    if valid.shape != (nenv,) or valid.dtype != bool or local.shape != slots or local.dtype != bool:
        raise ValueError("expected boolean environment and direction masks")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("expected a vector of reset indices")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset index outside batch")
    reset = np.zeros(nenv, dtype=bool)
    reset[ids.astype(np.intp)] = True
    if any(not np.all(np.isfinite(time[valid]) & (time[valid] >= 0)) for time in (dt, tau)):
        raise ValueError("expected finite nonnegative dt and tau")

    moving = valid & (dt > 0)
    decay = np.full((moving.sum(), 1), -np.inf, dtype=dtype)
    times = tau[moving, None]
    np.divide(-dt[moving, None], times, out=decay, where=times > 0)
    retention = np.exp(decay)
    innovation = np.sqrt(-np.expm1(2 * decay))

    def advance(previous, sample):
        state = previous.copy()
        state[valid & reset] = 0
        state[moving] = retention * state[moving] + innovation * sample[moving]
        return state

    common = advance(history.common, common_sample)
    independent = advance(history.independent, independent_sample)
    active = valid[:, None] & (body_id > 0) & (body_id < nbody) & (scale != 0)
    rows, slots_used = np.nonzero(active)
    groups = group_id[active]
    weight = coefficient[active]
    if np.any(groups < 0) or np.any(groups >= ngroup) or not np.all(np.abs(weight) <= 1):
        raise ValueError("invalid group or common weight")
    amplitude = scale[active] * (weight * common[rows, groups] + np.sqrt(1 - weight**2) * independent[active])
    target = rows, body_id[rows, slots_used]
    quat = xquat[target]
    axis = direction[active]
    axis = np.where(local[active, None], _math.rotate(axis, quat), axis)
    force = amplitude[:, None] * axis
    arm = (xpos[target] - xipos[target]) + _math.rotate(local_pos[active], quat)
    load = np.zeros((nenv, nbody, 6), dtype=dtype)
    np.add.at(load, target, np.concatenate((force, np.cross(arm, force)), axis=-1))
    return load, LoadHistory(common, independent)
