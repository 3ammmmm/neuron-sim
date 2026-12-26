"""Fixed-capacity perspective depth views in a rigid reference frame."""

from typing import NamedTuple

import numpy as np


class DepthPointView(NamedTuple):
    points: np.ndarray
    source_pixel: np.ndarray
    count: np.ndarray
    overflow: np.ndarray
    invalid: np.ndarray


def _rigid(position, rotation):
    gram = rotation.swapaxes(-1, -2) @ rotation
    orthogonal = (abs(gram - np.eye(3, dtype=rotation.dtype)) <= 16 * np.finfo(rotation.dtype).eps).all((-2, -1))
    handed = (np.cross(rotation[..., 0], rotation[..., 1]) * rotation[..., 2]).sum(-1) > 0
    return np.isfinite(position).all(-1) & orthogonal & handed


def depth_point_view(depth, cam_xpos, cam_xmat, intrinsics, capacity, *, ray_distance=False, selected=True,
                     depth_min=0, depth_max=np.inf, ref_xpos=None, ref_xmat=None) -> DepthPointView:
    """Unproject (E,C,H,W) to (E,C,capacity,3), in row-major pixel order.

    Camera poses (E,C,3)/(E,C,3,3) and optional reference poses (E,3)/(E,3,3)
    map local to world. The reference defaults to world. Intrinsics (fx,fy,cx,cy)
    in top-left edge coordinates, ray_distance and inclusive input depth limits
    broadcast over (E,C). Pixel centres are half-integers; selected broadcasts
    over depth. False ray_distance means axial depth along camera -Z.

    Per frame, count is written length, overflow means additional valid points.
    Unused points are zero, source_pixel (row * W + column) is padded with -1.
    Invalid flags bad calibration/poses/limits or a selected nonpositive,
    nonfinite or unrepresentable sample, not ordinary range or mask rejection.
    """
    if depth.ndim != 4 or depth.dtype not in (np.float32, np.float64):
        raise ValueError('depth must be float32 or float64 (E,C,H,W)')
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('capacity must be a nonnegative integer')
    capacity = int(capacity)
    nenv, ncam, height, width = depth.shape
    frames = (nenv, ncam)
    dtype = depth.dtype
    if cam_xpos.shape != (*frames, 3) or cam_xmat.shape != (*frames, 3, 3):
        raise ValueError('expected camera positions and rotations per frame')
    if cam_xpos.dtype != dtype or cam_xmat.dtype != dtype:
        raise TypeError('camera poses must share depth precision')
    if np.shape(intrinsics)[-1:] != (4,):
        raise ValueError('expected fx, fy, cx, cy')
    if np.asarray(selected).dtype != bool or np.asarray(ray_distance).dtype != bool:
        raise TypeError('selected and ray_distance must be boolean')
    selected = np.broadcast_to(selected, depth.shape)
    ray_distance = np.broadcast_to(ray_distance, frames)
    lens = np.broadcast_to(np.asarray(intrinsics, dtype), (*frames, 4))
    lower = np.broadcast_to(np.asarray(depth_min, dtype), frames)
    upper = np.broadcast_to(np.asarray(depth_max, dtype), frames)
    origin = np.broadcast_to(np.asarray(0 if ref_xpos is None else ref_xpos, dtype), (nenv, 3))[:, None]
    basis = np.eye(3, dtype=dtype) if ref_xmat is None else np.asarray(ref_xmat, dtype)
    basis = np.broadcast_to(basis, (nenv, 3, 3))[:, None]

    with np.errstate(invalid='ignore', divide='ignore', over='ignore', under='ignore'):
        valid = _rigid(cam_xpos, cam_xmat) & _rigid(origin, basis)
        valid &= np.isfinite(lens).all(-1) & (lens[..., :2] > 0).all(-1)
        valid &= (lower >= 0) & np.isfinite(lower) & (upper >= lower)
        fx, fy, cx, cy = np.moveaxis(lens, -1, 0)[..., None, None]
        direction = np.empty((*depth.shape, 3), dtype)
        direction[..., 0] = (np.arange(width, dtype=dtype) + 0.5 - cx) / fx
        direction[..., 1] = (cy - (np.arange(height, dtype=dtype)[:, None] + 0.5)) / fy
        direction[..., 2] = -1
        length = np.hypot(np.hypot(direction[..., 0], direction[..., 1]), 1)
        direction /= np.where(ray_distance[..., None, None], length, 1)[..., None]
        local = direction * depth[..., None]
        rotation = basis.swapaxes(-1, -2) @ cam_xmat
        offset = (basis.swapaxes(-1, -2) @ (cam_xpos - origin)[..., None])[..., 0]
        points = np.einsum('ecij,echwj->echwi', rotation, local) + offset[..., None, None, :]

    measured = (depth > 0) & np.isfinite(depth)
    in_range = (depth >= lower[..., None, None]) & (depth <= upper[..., None, None])
    finite = np.isfinite(points).all(-1)
    invalid = ~valid | (selected & (~measured | (in_range & ~finite))).any((-2, -1))
    keep = selected & measured & in_range & finite & valid[..., None, None]
    keep = keep.reshape(*frames, height * width)
    total = keep.sum(-1, dtype=np.int32)
    rank = np.cumsum(keep, axis=-1, dtype=np.int32) - 1
    slot = np.where(keep & (rank < capacity), rank, capacity)
    source = np.full((*frames, capacity + 1), -1, np.int32)
    packed = np.zeros((*frames, capacity + 1, 3), dtype)
    np.put_along_axis(source, slot, np.arange(height * width, dtype=np.int32), axis=2)
    np.put_along_axis(packed, slot[..., None], points.reshape(*frames, height * width, 3), axis=2)
    return DepthPointView(packed[:, :, :capacity].copy(), source[..., :capacity].copy(),
                          np.minimum(total, capacity), total > capacity, invalid)
