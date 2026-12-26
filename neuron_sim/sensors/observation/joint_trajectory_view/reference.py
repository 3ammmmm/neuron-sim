"""Batched cubic joint trajectories in MuJoCo position and velocity coordinates."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import JointType, Model


def _cubic(delta, start_rate, end_rate, duration, phase):
    remaining = 1 - phase
    offset = phase**2 * (1 + 2 * remaining) * delta + duration * phase * remaining * (
        remaining * start_rate - phase * end_rate
    )
    rate = (
        6 * phase * remaining * delta / duration
        + remaining * (1 - 3 * phase) * start_rate
        + phase * (3 * phase - 2) * end_rate
    )
    return offset, rate


def _angular_map(vector, rate, *, inverse):
    """Right Jacobian of Exp (or its inverse on the chosen short arc)."""
    axis, angle = _math.normalize_with_norm(vector)
    half = angle[:, None] * 0.5
    if inverse:
        first = half
        second = 1 - np.divide(half, np.tan(half), out=np.ones_like(half), where=half != 0)
    else:
        first = -np.sin(half) * np.sinc(half / np.pi)
        second = 1 - np.sinc(angle[:, None] / np.pi)
    cross = np.cross(axis, rate)
    return rate + first * cross + second * np.cross(axis, cross)


def _aligned(start, end):
    relative = _math.quat_mul(_math.quat_inv(start), end)
    scalar, axis = relative[:, 0], relative[:, 1:]
    dominant = np.take_along_axis(axis, np.argmax(abs(axis), axis=1)[:, None], axis=1)[:, 0]
    flip = (scalar < 0) | ((scalar == 0) & (dominant < 0))
    return np.where(flip[:, None], -end, end)


def joint_trajectory_view(m: Model, qpos0, qvel0, qpos1, qvel1, t0, t1, time, *, active=None):
    """Return independent (qpos, qvel) snapshots, clamping time to endpoint states.

    States are same-precision float32/64 (nenv, nq/nv) arrays with unit wxyz
    quaternions. Times are scalars or (nenv,) in state precision. Active rows
    require finite times and positive finite duration; inactive rows retain
    the first state verbatim. Model addresses are independent in nq and nv.

    Scalars (including unwrapped hinges) and free translations use Hermite
    cubics. Ball and free rotations use q0 Exp(r), with local angular rates.
    Choose the end sign nearest q0, including at clamped times; at exactly pi
    the first largest-magnitude local axis component is positive. Endpoint
    rates can drive the cubic beyond the principal arc; never rewrap it.
    """
    if qpos0.ndim != 2 or qpos0.shape[1] != m.nq:
        raise ValueError("expected qpos0 (nenv, nq)")
    nenv, dtype = len(qpos0), qpos0.dtype
    if dtype not in (np.float32, np.float64) or any(state.dtype != dtype for state in (qvel0, qpos1, qvel1)):
        raise TypeError("states must share float32 or float64 dtype")
    if qpos1.shape != qpos0.shape or qvel0.shape != (nenv, m.nv) or qvel1.shape != qvel0.shape:
        raise ValueError("inconsistent state shapes")
    if active is None:
        active = np.ones(nenv, dtype=bool)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("expected boolean active (nenv,)")
    rows = np.flatnonzero(active)
    start, end, query = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,))[rows] for value in (t0, t1, time))
    with np.errstate(over="ignore", invalid="ignore"):
        span = end - start
    if not np.all(np.isfinite(span) & (span > 0) & np.isfinite(query)):
        raise ValueError("active times must be finite with positive finite duration")

    last = rows[query >= end]
    inside = (query > start) & (query < end)
    mid = rows[inside]
    duration = span[inside, None]
    phase = (query[inside, None] - start[inside, None]) / duration
    qpos, qvel = qpos0.copy(), qvel0.copy()
    qpos[last], qvel[last] = qpos1[last], qvel1[last]
    for kind, pos, dof in zip(m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, strict=True):
        if kind != JointType.BALL:
            width = 3 if kind == JointType.FREE else 1
            coords, speeds = slice(pos, pos + width), slice(dof, dof + width)
            origin = qpos0[mid, coords]
            offset, rate = _cubic(qpos1[mid, coords] - origin, qvel0[mid, speeds], qvel1[mid, speeds], duration, phase)
            qpos[mid, coords], qvel[mid, speeds] = origin + offset, rate
            if kind != JointType.FREE:
                continue
            pos, dof = pos + width, dof + width

        quat, omega = slice(pos, pos + 4), slice(dof, dof + 3)
        qpos[last, quat] = _aligned(qpos0[last, quat], qpos1[last, quat])
        origin = qpos0[mid, quat]
        delta = _math.quat_sub(_aligned(origin, qpos1[mid, quat]), origin)
        end_rate = _angular_map(delta, qvel1[mid, omega], inverse=True)
        vector, rate = _cubic(delta, qvel0[mid, omega], end_rate, duration, phase)
        qpos[mid, quat] = _math.quat_integrate(origin, vector, 1)
        qvel[mid, omega] = _angular_map(vector, rate, inverse=False)
    return qpos, qvel
