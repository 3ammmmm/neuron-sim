"""Per-environment rigid mount errors without changes to the shared model."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


def _compose(pos, quat, offset, rotation):
    return pos + _math.rotate(offset, quat), _math.quat_mul(quat, rotation)


def _groups(group_ids, nsensor, ngroup):
    groups = np.asarray(group_ids)
    if (groups.shape != (nsensor,) or groups.dtype.kind not in 'iu'
            or np.any(groups < 0) or np.any(groups >= ngroup)):
        raise ValueError('expected one valid group index per sensor')
    return groups


def _delta(samples, bounds, selected, dtype):
    if samples.dtype != dtype or samples.ndim != 3 or len(samples) != len(selected) or samples.shape[2] != 6:
        raise ValueError('expected samples (E,N,6) in nominal precision')
    unit = samples[selected]
    if not np.all((unit >= 0) & (unit <= 1)):
        raise ValueError('selected samples must be in [0,1]')
    limits = np.broadcast_to(np.asarray(bounds, dtype=dtype), (samples.shape[1], 6, 2))
    low, high = limits[..., 0], limits[..., 1]
    if not np.isfinite(limits).all() or np.any(low > high):
        raise ValueError('expected finite ordered bounds')
    values = np.where(unit == 1, high, low + unit * (high - low))
    axis, angle = _math.normalize_with_norm(values[..., 3:])
    return values[..., :3], _math.axis_angle_to_quat(axis, angle)


def sensor_mount_randomization(site_pos, site_quat, group_ids, *, group_samples=None, group_bounds=0,
                               sensor_samples=None, sensor_bounds=0, current=None, selected=None, restore=False):
    """Return local (pos, quat) arrays (E,S,3/4), using unit wxyz quaternions.

    Nominal (S,3/4) poses are relative to support frames. group_ids[S]
    indexes group_samples[E,G,6]; sensor_samples[E,S,6] gives independent
    errors. Bounds broadcast to (G or S,6,2): low/high for translation xyz
    and rotation-vector xyz in radians. Samples are unit interval variates.
    Local transform = support error @ nominal @ sensor error.

    Unselected rows of the boolean mask retain current (default nominal).
    Restore needs only current and nominal poses, not samples or bounds.
    """
    pos, quat = np.asarray(site_pos), np.asarray(site_quat)
    dtype = pos.dtype
    if pos.ndim != 2 or pos.shape[1] != 3 or quat.shape != (len(pos), 4):
        raise ValueError('expected nominal poses (S,3) and (S,4)')
    if dtype not in (np.float32, np.float64) or quat.dtype != dtype:
        raise ValueError('expected matching float32 or float64 poses')
    lengths = np.linalg.norm(quat, axis=-1)
    if not np.isfinite(pos).all() or not np.allclose(lengths, 1, rtol=16 * np.finfo(dtype).eps, atol=0):
        raise ValueError('expected finite nominal positions and unit quaternions')
    if current is None:
        if restore or sensor_samples is None:
            raise ValueError('expected current for restore or samples for initialization')
        nenv = len(sensor_samples)
        current = (np.broadcast_to(pos, (nenv, *pos.shape)), np.broadcast_to(quat, (nenv, *quat.shape)))
    current_pos, current_quat = map(np.asarray, current)
    nenv = len(current_pos)
    if (current_pos.shape != (nenv, *pos.shape) or current_quat.shape != (nenv, *quat.shape)
            or current_pos.dtype != dtype or current_quat.dtype != dtype):
        raise ValueError('current must match batched nominal poses')
    rows = np.ones(nenv, bool) if selected is None else np.asarray(selected)
    if rows.shape != (nenv,) or rows.dtype != bool:
        raise ValueError('expected boolean selected (E,)')
    result_pos, result_quat = current_pos.copy(), current_quat.copy()
    if restore or not rows.any():
        result_pos[rows], result_quat[rows] = pos, quat
        return result_pos, result_quat

    shared_pos, shared_quat = _delta(np.asarray(group_samples), group_bounds, rows, dtype)
    groups = _groups(group_ids, len(pos), shared_pos.shape[1])
    offset, rotation = _delta(np.asarray(sensor_samples), sensor_bounds, rows, dtype)
    if offset.shape[1] != len(pos):
        raise ValueError('expected one independent sample per sensor')
    local_pos, local_quat = _compose(pos, quat, offset, rotation)
    shift, turn = shared_pos[:, groups], shared_quat[:, groups]
    moved, oriented = _compose(shift, turn, local_pos, local_quat)
    no_turn = ~np.any(turn[..., 1:], axis=-1, keepdims=True)
    no_shift = ~np.any((shift != 0) | (offset != 0), axis=-1, keepdims=True)
    no_rotation = ~np.any(rotation[..., 1:], axis=-1, keepdims=True)
    result_pos[rows] = np.where(no_turn & no_shift, pos, moved)
    result_quat[rows] = np.where(no_turn & no_rotation, quat, oriented)
    return result_pos, result_quat


def sensor_mount_world(pos, quat, group_ids, xpos, xquat):
    """Compose local mounts (E,S,3/4) with unit support poses (E,G,3/4)."""
    if (pos.ndim != 3 or pos.shape[-1] != 3 or quat.shape != (*pos.shape[:2], 4)
            or xpos.ndim != 3 or xpos.shape[-1] != 3 or xquat.shape != (*xpos.shape[:2], 4)
            or len(pos) != len(xpos) or pos.dtype not in (np.float32, np.float64)
            or not (pos.dtype == quat.dtype == xpos.dtype == xquat.dtype)):
        raise ValueError('incompatible mount and support poses')
    groups = _groups(group_ids, pos.shape[1], xpos.shape[1])
    return _compose(xpos[:, groups], xquat[:, groups], pos, quat)
