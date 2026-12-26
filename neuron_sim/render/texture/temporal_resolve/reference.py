"""Reproject and resolve linear RGB in independent batched camera views."""

from typing import NamedTuple

import numpy as np


class TemporalFrame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    instance_id: np.ndarray
    valid: np.ndarray
    camera_id: np.ndarray


class TemporalResolve(NamedTuple):
    history: TemporalFrame
    history_valid: np.ndarray


def _valid(frame, shape, dtype):
    if (frame.rgb.shape != (*shape, 3) or frame.camera_id.shape != shape[:2]
            or any(field.shape != shape for field in (frame.depth, frame.instance_id, frame.valid))):
        raise ValueError('inconsistent frame shapes')
    if (frame.rgb.dtype != dtype or frame.depth.dtype != dtype or frame.valid.dtype != bool
            or frame.instance_id.dtype.kind != 'i' or frame.camera_id.dtype.kind not in 'iu'):
        raise ValueError('expected matching floats, boolean validity and integer IDs')
    return (frame.valid & np.isfinite(frame.depth) & (frame.depth > 0) & (frame.instance_id >= 0)
            & np.isfinite(frame.rgb).all(axis=-1))


def temporal_resolve(current: TemporalFrame, previous: TemporalFrame | None, displacement, motion_valid,
                     reset=False, *, depth_tolerance=0.01, history_weight=0.9) -> TemporalResolve:
    """Return the next frame snapshot and a mask of accepted previous samples.

    Depth, stable instance ID and masks use (E,C,H,W); camera IDs use (E,C).
    RGB and displacement append 3 and 2 channels. As in render_motion, xy is
    current minus previous in normalized top-left coordinates. Sample the texel
    containing the back-projected center (half-open bounds). Compare positive
    axial depths with an inclusive absolute tolerance. Clip each history channel
    to valid current 3x3 extrema before blending. Reset is scalar or per environment.
    Invalid current samples become black with depth and ID -1. Rejected history
    does not prevent a valid current sample from starting new history.
    """
    shape = current.depth.shape
    nenv, ncam, height, width = shape
    dtype = current.depth.dtype
    reset = np.asarray(reset)
    if (dtype not in (np.float32, np.float64) or displacement.dtype != dtype
            or displacement.shape != (*shape, 2) or motion_valid.shape != shape or motion_valid.dtype != bool
            or reset.dtype != bool or reset.shape not in ((), (nenv,)) or min(height, width) < 1):
        raise ValueError('invalid image dimensions, motion or reset mask')
    if not 0 <= history_weight <= 1 or not np.isfinite(depth_tolerance) or depth_tolerance < 0:
        raise ValueError('expected a unit interval weight and nonnegative finite depth tolerance')

    valid = _valid(current, shape, dtype)
    rgb = np.where(valid[..., None], current.rgb, 0)
    history = TemporalFrame(rgb, np.where(valid, current.depth, -1), np.where(valid, current.instance_id, -1),
                            valid, current.camera_id.copy())
    if previous is None:
        return TemporalResolve(history, np.zeros(shape, bool))

    old_valid = _valid(previous, shape, dtype)
    same_view = (current.camera_id == previous.camera_id) & ~reset.reshape(-1, 1)
    accepted = valid & motion_valid & same_view[..., None, None] & (np.abs(displacement) <= 1).all(axis=-1)
    motion = np.where(accepted[..., None], displacement, 0)
    col = np.arange(width, dtype=dtype) + 0.5 - motion[..., 0] * width
    row = np.arange(height, dtype=dtype)[:, None] + 0.5 - motion[..., 1] * height
    accepted &= (col >= 0) & (col < width) & (row >= 0) & (row < height)
    env, camera = np.ogrid[:nenv, :ncam]
    source = (env[..., None, None], camera[..., None, None],
              row.astype(np.intp).clip(0, height - 1), col.astype(np.intp).clip(0, width - 1))
    accepted &= old_valid[source] & (previous.instance_id[source] == current.instance_id)
    delta = np.subtract(previous.depth[source], current.depth, where=accepted, out=np.zeros_like(current.depth))
    accepted &= np.abs(delta) <= dtype.type(depth_tolerance)

    if not accepted.any():
        return TemporalResolve(history, accepted)
    padded = np.pad(rgb, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)))
    covered = np.pad(valid, ((0, 0), (0, 0), (1, 1), (1, 1)))
    lower, upper = rgb.copy(), rgb.copy()
    for dy, dx in np.ndindex(3, 3):
        region = np.s_[:, :, dy:dy+height, dx:dx+width]
        np.minimum(lower, padded[region], out=lower, where=covered[region][..., None])
        np.maximum(upper, padded[region], out=upper, where=covered[region][..., None])
    clipped = np.clip(previous.rgb[source][accepted], lower[accepted], upper[accepted])
    weight = dtype.type(history_weight)
    rgb[accepted] = (1 - weight) * rgb[accepted] + weight * clipped
    return TemporalResolve(history, accepted)
