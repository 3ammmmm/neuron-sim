"""Batched pinhole observations of body-local markers, without rendering."""

from typing import NamedTuple

import numpy as np


class MarkerCameraView(NamedTuple):
    world: np.ndarray
    camera: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    occluded: np.ndarray


def run(xpos, xmat, cam_xpos, cam_xmat, bodyid, camid, local_points, intrinsics,
        width, height, *, near=0., far=np.inf, raster_depth=None) -> MarkerCameraView:
    """Select one body and camera per (environment, marker).

    Poses are Data arrays (E,B/C,3) and (E,B/C,3,3), local to world.
    Points (M,3) or (E,M,3) and integer IDs broadcast over (E,M).
    Intrinsics (fx,fy,cx,cy) in pixels and clip distances broadcast over (E,C).
    Bad IDs or nonfinite poses/points zero the observation. Otherwise keep
    signed axial depth (-Z) and, for positive depth, unclipped top-left xy.
    Valid means near < depth <= far and xy in [0,width) x [0,height).
    Occlusion does not change validity: only valid markers behind
    a finite positive sample at floor(xy) in (E,C,H,W) are marked occluded.
    Without a buffer all occlusion bits are false.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
            array.dtype != dtype for array in (xmat, cam_xpos, cam_xmat)):
        raise TypeError('poses must share float32 or float64 precision')
    for pos, mat in ((xpos, xmat), (cam_xpos, cam_xmat)):
        if (pos.ndim != 3 or pos.shape[0] != xpos.shape[0] or pos.shape[-1] != 3
                or mat.shape != (*pos.shape, 3)):
            raise ValueError('expected batched positions and rotation matrices')
    if any(not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size <= 0
           for size in (width, height)):
        raise ValueError('width and height must be positive integers')
    views = cam_xpos.shape[:2]
    if raster_depth is not None and (raster_depth.shape != (*views, height, width)
                                     or raster_depth.dtype != dtype):
        raise ValueError('expected raster_depth (E,C,H,W) with pose precision')
    lens = np.asarray(intrinsics, dtype=dtype)
    if lens.shape[-1:] != (4,):
        raise ValueError('expected (fx,fy,cx,cy)')
    lens = np.broadcast_to(lens, (*views, 4))
    near, far = (np.broadcast_to(np.asarray(value, dtype=dtype), views) for value in (near, far))
    if (not np.isfinite(lens).all() or np.any(lens[..., :2] <= 0)
            or not np.all((near >= 0) & (near < far))):
        raise ValueError('expected finite intrinsics, positive focal lengths and 0 <= near < far')

    points = np.asarray(local_points, dtype=dtype)
    if points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError('expected local_points (M,3) or (E,M,3)')
    shape = (views[0], points.shape[-2])
    points = np.broadcast_to(points, (*shape, 3))
    body, cam = (np.broadcast_to(ids, shape) for ids in (bodyid, camid))
    if any(ids.size and ids.dtype.kind not in 'iu' for ids in (body, cam)):
        raise TypeError('bodyid and camid must be integer indices')
    world = np.zeros((*shape, 3), dtype)
    camera = np.zeros_like(world)
    xy = np.zeros((*shape, 2), dtype)
    depth = np.zeros(shape, dtype)
    valid = np.zeros(shape, bool)
    occluded = np.zeros_like(valid)
    selected = ((body >= 0) & (body < xpos.shape[1]) & (cam >= 0) & (cam < views[1])
                & np.isfinite(points).all(axis=-1))
    rows = np.nonzero(selected)
    bodies = (rows[0], body[rows].astype(np.intp))
    cameras = (rows[0], cam[rows].astype(np.intp))
    with np.errstate(invalid='ignore', over='ignore'):
        position = xpos[bodies] + np.einsum('nij,nj->ni', xmat[bodies], points[rows])
        relative = position - cam_xpos[cameras]
        local = np.einsum('nji,nj->ni', cam_xmat[cameras], relative)
        finite = np.isfinite(local).all(axis=-1)
        world[rows] = np.where(finite[:, None], position, 0)
        camera[rows] = np.where(finite[:, None], local, 0)
        axial = np.where(finite, -local[:, 2], 0)
        depth[rows] = axial
        fx, fy, cx, cy = lens[cameras].T
        divisor = np.where(axial > 0, axial, 1)
        pixels = np.stack((cx + fx * local[:, 0] / divisor, cy - fy * local[:, 1] / divisor), axis=-1)
    projected = (axial > 0) & np.isfinite(pixels).all(axis=-1)
    xy[rows] = np.where(projected[:, None], pixels, 0)
    inside = (projected & (axial > near[cameras]) & (axial <= far[cameras])
              & (pixels >= 0).all(axis=-1) & (pixels[:, 0] < width) & (pixels[:, 1] < height))
    valid[rows] = inside
    if raster_depth is not None:
        col, row = pixels[inside].astype(np.intp).T
        sample = raster_depth[rows[0][inside], cameras[1][inside], row, col]
        occluded[valid] = np.isfinite(sample) & (sample > 0) & (sample < axial[inside])
    return MarkerCameraView(world, camera, xy, depth, valid, occluded)
