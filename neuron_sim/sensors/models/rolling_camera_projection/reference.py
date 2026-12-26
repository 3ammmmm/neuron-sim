"""Row-sampled pinhole projection of rigidly moving points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class RollingProjection(NamedTuple):
    time: np.ndarray
    cam_pos: np.ndarray
    cam_quat: np.ndarray
    world: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    valid: np.ndarray


def _sample(poses, time):
    finite = np.isfinite(poses).all(axis=(-2, -1))
    poses = np.where(finite[..., None, None], poses, 0)
    quat = poses[..., 3:]
    scale = np.max(np.abs(quat), axis=-1, keepdims=True)
    valid = finite & (scale[..., 0] > 0).all(axis=-1)
    unit = _math.normalize(quat / np.where(scale > 0, scale, 1))
    start, end = unit[..., 0, :], unit[..., 1, :]
    delta = _math.quat_mul(_math.quat_inv(start), end)
    flip = delta[..., :1] < 0
    delta = np.where(flip, -delta, delta)
    axis, angle = _math.quat_to_axis_angle(delta)
    rotation = _math.quat_mul(start, _math.axis_angle_to_quat(axis, time * angle))
    fraction = time[..., None]
    rotation = np.where(fraction == 0, start, rotation)
    rotation = np.where(fraction == 1, np.where(flip, -end, end), rotation)
    position = (1 - fraction) * poses[..., 0, :3] + fraction * poses[..., 1, :3]
    return position, rotation, valid


def run(cam_pose, object_pose, local_points, intrinsics, height, *, offset=0., span=1., direction=1, near=0.):
    """Project every point at every row time, without rasterization or row matching.

    cam_pose (E,C,2,7) and object_pose (E,I,2,7) give frame start/end
    local-to-world xyz,wxyz. Translation is linear, rotation shortest-arc.
    local_points broadcasts to (E,I,P,3). Intrinsics (fx,fy,cx,cy), offset,
    span, direction and near are per view (broadcast over E,C). Optical axis
    is -Z, pixel x right and y down. Only depth > near is accepted; there
    is no lateral clipping. Both endpoints must be finite with nonzero quats.

    First and last read rows sample offset and offset+span in frame fractions
    (one row samples the midpoint); direction -1 reads bottom first, +1 top
    first. Zero span samples offset everywhere. Time and camera poses have
    leading axes E,C,H; world points and projections use E,C,H,I,P. Bad poses
    zero their own samples; invalid projections have zero xy and depth.
    """
    cam_pose, object_pose = np.asarray(cam_pose), np.asarray(object_pose)
    dtype = cam_pose.dtype
    if dtype not in (np.float32, np.float64) or object_pose.dtype != dtype:
        raise ValueError('poses must have matching float32 or float64 precision')
    if (any(pose.ndim != 4 or pose.shape[-2:] != (2, 7) for pose in (cam_pose, object_pose))
            or cam_pose.shape[0] != object_pose.shape[0]):
        raise ValueError('expected pose pairs (E,C,2,7) and (E,I,2,7)')
    if not isinstance(height, (int, np.integer)) or height < 1:
        raise ValueError('height must be a positive integer')
    points = np.asarray(local_points, dtype=dtype)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError('expected local points ending in (P,3)')
    points = np.broadcast_to(points, (*object_pose.shape[:2], *points.shape[-2:]))
    views = cam_pose.shape[:2]
    calibration = np.asarray(intrinsics, dtype=dtype)
    if calibration.shape[-1:] != (4,):
        raise ValueError('expected (fx, fy, cx, cy) per camera')
    calibration = np.broadcast_to(calibration, (*views, 4))
    offset, span, direction, near = (np.broadcast_to(np.asarray(value, dtype=dtype), views)
                                     for value in (offset, span, direction, near))
    if (not np.isfinite(calibration).all() or np.any(calibration[..., :2] <= 0)
            or not np.isfinite(near).all() or np.any(near < 0)):
        raise ValueError('expected finite calibration, positive focal lengths and nonnegative near')
    if not np.all((offset >= 0) & (span >= 0) & (offset + span <= 1) & (np.abs(direction) == 1)):
        raise ValueError('readout must lie within [0,1] with direction +1 or -1')

    rows = np.linspace(0, 1, height, dtype=dtype) if height > 1 else np.array([.5], dtype=dtype)
    time = offset[..., None] + span[..., None] * np.where(direction[..., None] > 0, rows, rows[::-1])
    cam_pos, cam_quat, cam_ok = _sample(cam_pose[:, :, None], time)
    pos, quat, obj_ok = _sample(object_pose[:, None, None], time[..., None])
    point_ok = np.isfinite(points).all(axis=-1)
    points = np.where(point_ok[..., None], points, 0)
    world = pos[..., None, :] + _math.rotate(points[:, None, None], quat[..., None, :])
    world_ok = obj_ok[..., None] & point_ok[:, None, None] & np.isfinite(world).all(axis=-1)
    world = np.where(world_ok[..., None], world, 0)
    relative = world - cam_pos[..., None, None, :]
    camera = _math.rotate(relative, _math.quat_inv(cam_quat)[..., None, None, :])
    depth = -camera[..., 2]
    valid = world_ok & cam_ok[..., None, None] & (depth > near[..., None, None, None])
    lens = calibration[:, :, None, None, None, :]
    focal = lens[..., :2] * np.array([1, -1], dtype=dtype)
    xy = lens[..., 2:] + focal * (camera[..., :2] / np.where(valid, depth, 1)[..., None])
    valid &= np.isfinite(xy).all(axis=-1) & np.isfinite(depth)
    return RollingProjection(time, np.where(cam_ok[..., None], cam_pos, 0), np.where(cam_ok[..., None], cam_quat, 0),
                             world, np.where(valid[..., None], xy, 0), np.where(valid, depth, 0), valid)
