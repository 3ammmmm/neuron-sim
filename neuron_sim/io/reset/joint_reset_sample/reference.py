"""Indexed reset of scalar joints from supplied uniform samples."""

import numpy as np


def _sample(bounds, unit):
    low, high = bounds.T
    if not np.all((unit >= 0) & (unit <= 1)):
        raise ValueError('selected samples must be in [0, 1]')
    if np.any(low > high):
        raise ValueError('empty reset interval')
    return np.clip((1 - unit) * low + unit * high, low, high)


def joint_reset_sample(qpos, qvel, *, qpos0, qvel0, pos_range, vel_range, jnt_limited, jnt_range,
                       pos_unit, vel_unit, env_ids=None):
    """Return new qpos, qvel and a boolean (E,) commit mask; never mutate inputs.

    Current states and independent unit samples are (E,J), indexed by row,
    not request order. None selects all rows, repeats select a row once.
    Shared initial states and boolean limit flags are (J,); (J,2) ranges
    are additive offsets except for absolute position limits. All real
    arrays share float32 or float64 precision. Only enabled limits and
    selected samples are read. Invalid inputs or empty intersections reject
    the call; a singleton intersection is a valid fixed position.
    """
    if qpos.ndim != 2 or qpos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 qpos of shape (E,J)')
    nenv, njoint = qpos.shape
    for shape, arrays in ((qpos.shape, (qvel, pos_unit, vel_unit)), ((njoint,), (qpos0, qvel0)),
                          ((njoint, 2), (pos_range, vel_range, jnt_range))):
        if any(array.shape != shape or array.dtype != qpos.dtype for array in arrays):
            raise ValueError(f'expected {qpos.dtype} arrays of shape {shape}')
    if jnt_limited.shape != (njoint,) or jnt_limited.dtype != bool:
        raise ValueError('expected boolean jnt_limited of shape (J,)')

    rows = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise TypeError('env_ids must be a one-dimensional integer sequence')
    if np.any(rows < 0) or np.any(rows >= nenv):
        raise IndexError('env_ids out of range')
    committed = np.zeros(nenv, dtype=bool)
    committed[rows.astype(np.intp, copy=False)] = True

    limits = jnt_range[jnt_limited]
    for bounds in (pos_range, vel_range, limits):
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError('expected finite ordered ranges')
    with np.errstate(over='ignore', invalid='ignore'):
        position = qpos0[:, None] + pos_range
        velocity = qvel0[:, None] + vel_range
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite reset interval')
    position[jnt_limited, 0] = np.maximum(position[jnt_limited, 0], limits[:, 0])
    position[jnt_limited, 1] = np.minimum(position[jnt_limited, 1], limits[:, 1])
    sampled_pos = _sample(position, pos_unit[committed])
    sampled_vel = _sample(velocity, vel_unit[committed])
    new_pos, new_vel = qpos.copy(), qvel.copy()
    new_pos[committed], new_vel[committed] = sampled_pos, sampled_vel
    return new_pos, new_vel, committed
