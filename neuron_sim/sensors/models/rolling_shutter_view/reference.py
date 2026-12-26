"""Sparse rolling-shutter observations on an absolute two-frame timeline."""

from typing import NamedTuple

import numpy as np

from neuron_sim.sensors.models.rolling_camera_projection import reference as rolling_camera_projection


class RollingShutterView(NamedTuple):
    time: np.ndarray
    time_valid: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    valid: np.ndarray


def rolling_shutter_view(cam_pose, body_pose, local_points, intrinsics, frame_times, height, rows, *,
                         exposure_start, line_delay, exposure=0., direction=1, near=0.) -> RollingShutterView:
    """Observe every marker at each requested zero-based row, in input order.

    Camera (E,C,2,7) and body (E,B,2,7) poses are local-to-world xyz,wxyz
    at frame_times (E,2). Positions interpolate linearly and rotations take
    the shortest arc. Points broadcast to (E,B,P,3), intrinsics to (E,C,4)
    in fx,fy,cx,cy order. Cameras look down -Z; pixels increase right/down.

    Shutter settings broadcast to (E,C). The first scanned line opens at
    exposure_start, subsequent lines line_delay apart (zero for global).
    Direction +1 starts at the top, -1 at the bottom. Time and time_valid
    (E,C,R) refer to exposure centers, including both frame endpoints.
    Missing time coverage or non-increasing frames invalidate the row.
    Depth and valid are (E,C,R,B,P), xy adds a final pair. Invalid samples
    return zeros. Only depth > near is required, not image or row membership.
    """
    camera = np.asarray(cam_pose)
    if camera.ndim != 4 or camera.shape[2:] != (2, 7) or camera.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 camera poses (E,C,2,7)')
    nenv, ncam = camera.shape[:2]
    dtype = camera.dtype
    rows = np.asarray(rows)
    if not isinstance(height, (int, np.integer)) or height < 1:
        raise ValueError('expected positive integer height')
    if (rows.ndim != 1 or not rows.size or rows.dtype.kind not in 'iu'
            or np.any(rows < 0) or np.any(rows >= height)):
        raise ValueError('expected a nonempty vector of integer rows in [0,height)')
    frames = np.asarray(frame_times, dtype=dtype)
    lens = np.asarray(intrinsics, dtype=dtype)
    if frames.shape[-1:] != (2,) or lens.shape[-1:] != (4,):
        raise ValueError('expected two frame times and four camera intrinsics')
    start, stop = np.broadcast_to(frames, (nenv, 2)).T[:, :, None, None]
    lens = np.broadcast_to(lens, (nenv, ncam, 4))
    opened, delay, duration, scan, near = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, ncam))[..., None]
        for value in (exposure_start, line_delay, exposure, direction, near)
    )
    if (not all(np.isfinite(value).all() for value in (frames, opened, delay, duration))
            or np.any(delay < 0) or np.any(duration < 0) or np.any(abs(scan) != 1)):
        raise ValueError('expected finite times, nonnegative delay and exposure, and direction +/-1')
    rows = rows.astype(np.intp, copy=False)
    index = np.where(scan > 0, rows, int(height) - 1 - rows).astype(dtype)
    time = opened + index * delay + duration / 2
    covered = (stop > start) & (time >= start) & (time <= stop)
    fraction = np.divide(time - start, stop - start, out=np.zeros_like(time), where=covered)

    def per_row(values):
        shape = (nenv, ncam * rows.size, *values.shape[3:])
        return np.broadcast_to(values, (*time.shape, *values.shape[3:])).reshape(shape)

    sampled = rolling_camera_projection.run(
        per_row(camera[:, :, None]), body_pose, local_points, per_row(lens[:, :, None]),
        height=1, offset=per_row(fraction), span=0., near=per_row(near),
    )
    shape = (*time.shape, *sampled.depth.shape[-2:])
    valid = covered[..., None, None] & sampled.valid.reshape(shape)
    xy = np.where(valid[..., None], sampled.xy.reshape(*shape, 2), 0)
    depth = np.where(valid, sampled.depth.reshape(shape), 0)
    return RollingShutterView(time, covered, xy, depth, valid)
