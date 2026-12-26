"""Batched differences in generalized velocity coordinates."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import JointType


def _check_layout(model):
    kinds = model.jnt_type
    for table in (kinds, model.jnt_qposadr, model.jnt_dofadr):
        if table.shape != (model.njnt,) or table.dtype.kind not in 'iu':
            raise ValueError('expected integer joint tables of length njnt')
    if not np.isin(kinds, list(JointType)).all():
        raise ValueError('unknown joint type')
    for address, size, widths in ((model.jnt_qposadr, model.nq, [7, 4, 1, 1]),
                                  (model.jnt_dofadr, model.nv, [6, 3, 1, 1])):
        order = np.argsort(address)
        width = np.asarray(widths)[kinds[order]]
        if width.sum() != size or not np.array_equal(address[order], np.cumsum(width) - width):
            raise ValueError('joint addresses must partition the state')


def _unit(quat):
    scale = np.max(np.abs(quat), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError('zero quaternion')
    return _math.normalize(quat / scale)


def _rotation(start, end):
    relative = _math.quat_mul(_math.quat_inv(start), end)
    scalar = relative[:, 0]
    vector = relative[:, 1:]
    pivot = vector[np.arange(len(vector)), np.argmax(np.abs(vector), axis=1)]
    flip = (scalar < 0) | ((scalar == 0) & (pivot < 0))
    axis, angle = _math.quat_to_axis_angle(np.where(flip[:, None], -relative, relative))
    return axis * angle[:, None]


def joint_state_delta(model, qpos0, qpos1, dt, *, qvel0=None, env_ids=None):
    """Return (delta, qvel, rebuilt_qpos) without modifying either frame.

    Positions are (E,nq); delta and velocity are (E,nv), all float32 or
    all float64. Scalar or (E,) dt is nonnegative. Zero duration gives
    zero velocity but still computes and replays the geometric delta.
    Unselected rows retain qpos0 and qvel0 (default zero), with zero delta.
    None selects all rows; duplicate ids select once. Invalid joint tables,
    selected nonfinite inputs and zero quaternions reject the entire call.

    Hinge coordinates retain turns as in mj_differentiatePos. Nonzero wxyz
    quaternions are normalized. Local rotations use the shortest arc; at
    exactly pi the largest absolute axis component (first on ties) is positive.
    """
    _check_layout(model)
    if qpos0.ndim != 2 or qpos0.shape[1] != model.nq or qpos0.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 qpos0 of shape (E,nq)')
    nenv, dtype = len(qpos0), qpos0.dtype
    if qpos1.shape != qpos0.shape or qpos1.dtype != dtype:
        raise ValueError('qpos1 must match qpos0')
    if qvel0 is not None and (qvel0.shape != (nenv, model.nv) or qvel0.dtype != dtype):
        raise ValueError('qvel0 must match the velocity layout and precision')
    rows = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise TypeError('expected one-dimensional integer env_ids')
    if np.any(rows < 0) or np.any(rows >= nenv):
        raise IndexError('env_ids out of range')
    rows = np.unique(rows.astype(np.intp, copy=False))
    dt = np.asarray(dt)
    if dt.shape not in ((), (nenv,)) or dt.dtype.kind not in 'iuf':
        raise ValueError('expected real scalar or (E,) dt')
    selected_dt = np.broadcast_to(dt, (nenv,))[rows]
    with np.errstate(over='ignore', under='ignore'):
        duration = selected_dt.astype(dtype)
    if np.any(selected_dt < 0) or np.any((selected_dt > 0) & (duration == 0)):
        raise ValueError('expected nonnegative dt representable in the state precision')
    start, end = qpos0[rows], qpos1[rows]
    if not all(np.isfinite(array).all() for array in (duration, start, end)):
        raise ValueError('expected finite selected frames and finite nonnegative dt')

    delta = np.zeros((nenv, model.nv), dtype=dtype)
    rebuilt = qpos0.copy()
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        pos, dof = int(pos), int(dof)
        if kind != JointType.BALL:
            width = 3 if kind == JointType.FREE else 1
            linear = slice(pos, pos + width)
            change = end[:, linear] - start[:, linear]
            delta[rows, dof:dof + width] = change
            rebuilt[rows, linear] = start[:, linear] + change
            pos, dof = pos + width, dof + width
        if kind in (JointType.FREE, JointType.BALL):
            quat = slice(pos, pos + 4)
            origin = _unit(start[:, quat])
            rotation = _rotation(origin, _unit(end[:, quat]))
            delta[rows, dof:dof + 3] = rotation
            rebuilt[rows, quat] = _math.quat_integrate(origin, rotation, 1)

    velocity = np.zeros_like(delta) if qvel0 is None else qvel0.copy()
    velocity[rows] = 0
    moving = rows[duration > 0]
    velocity[moving] = delta[moving] / duration[duration > 0, None]
    return delta, velocity, rebuilt
