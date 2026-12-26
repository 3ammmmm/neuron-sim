"""Read-only mechanical load statistics for a batch of articulated systems."""

from typing import NamedTuple

import numpy as np


class LoadView(NamedTuple):
    utilization: np.ndarray
    excess: np.ndarray
    duration: np.ndarray
    peak: np.ndarray
    peak_time: np.ndarray


class JointLoadEnvelope(NamedTuple):
    time: np.ndarray
    dof: LoadView
    joint: LoadView


def _advance(utilization, excess, previous, reset, dt, time):
    if previous is None:
        duration = peak = peak_time = np.zeros_like(utilization)
    else:
        if any(field.shape != utilization.shape or field.dtype != utilization.dtype for field in previous):
            raise ValueError("incompatible load history")
        duration, peak, peak_time = (np.where(reset, 0, field) for field in previous[2:])
    duration = np.where(excess > 0, duration + dt, 0)
    peak_time = np.where(utilization > peak, time, peak_time)
    return LoadView(utilization, excess, duration, np.maximum(peak, utilization), peak_time)


def joint_load_envelope(load, positive, negative, jnt_dofadr, dt, *, valid=True, reset_ids=(), state=None):
    """Advance one sample, passing the returned state back for the same topology.

    load is (nenv, nv); positive and negative are (nv,) rating magnitudes
    in the same precision. Zero disables that direction. Boolean valid
    broadcasts to load. Invalid or disabled axes contribute zero, breaking
    their streak but preserving peaks. Joint utilization and absolute excess
    are separate maxima; any overloaded axis continues the joint streak.

    Reset listed rows before sampling. dt is scalar or (nenv,). Times are
    episode-relative step ends; ties keep the earliest peak, initially 0 at 0.
    """
    dtype = load.dtype
    if load.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 load matrix")
    nenv, nv = load.shape
    for rating in (positive, negative):
        if rating.shape != (nv,) or rating.dtype != dtype or not np.isfinite(rating).all() or np.any(rating < 0):
            raise ValueError("expected finite nonnegative per-axis ratings matching load precision")
    starts = np.asarray(jnt_dofadr)
    if starts.ndim != 1 or (starts.size and starts.dtype.kind not in 'iu'):
        raise ValueError("expected integer jnt_dofadr vector")
    if bool(starts.size) != bool(nv) or (nv and (starts[0] != 0 or starts[-1] >= nv
                                                or np.any(starts[1:] <= starts[:-1]))):
        raise ValueError("jnt_dofadr must partition all axes into nonempty joints")
    starts = starts.astype(np.intp, copy=False)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("expected finite positive dt")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("expected integer reset_ids")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.intp, copy=False)] = True
    if state is not None and (state.time.shape != (nenv,) or state.time.dtype != dtype):
        raise ValueError("incompatible episode clock")
    time = dt.copy() if state is None else np.where(reset, 0, state.time) + dt

    valid = np.broadcast_to(valid, load.shape)
    if valid.dtype != np.bool_ or not np.all(~valid | np.isfinite(load)):
        raise ValueError("expected boolean valid and finite valid loads")
    rating = np.where(load < 0, negative, positive)
    magnitude = np.where(valid & (rating > 0), np.abs(load), 0)
    utilization = np.divide(magnitude, rating, out=np.zeros_like(load), where=rating > 0)
    excess = np.maximum(magnitude - rating, 0)
    clocks = reset[:, None], dt[:, None], time[:, None]
    dof = _advance(utilization, excess, None if state is None else state.dof, *clocks)
    joint = _advance(np.maximum.reduceat(utilization, starts, axis=1),
                     np.maximum.reduceat(excess, starts, axis=1),
                     None if state is None else state.joint, *clocks)
    return JointLoadEnvelope(time, dof, joint)
