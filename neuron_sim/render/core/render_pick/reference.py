"""Pick from already rasterized, layered pinhole images."""

from typing import NamedTuple

import numpy as np


class RenderPick(NamedTuple):
    instance_id: np.ndarray
    primitive_id: np.ndarray
    valid: np.ndarray
    world_pos: np.ndarray


def render_pick(depth, instance_id, primitive_id, visible, alpha_pass, instance_layer, camera_layer,
                cam_xpos, cam_xmat, intrinsics, queries, near=0, far=np.inf) -> RenderPick:
    """Pick (camera, column, row) integer queries (E,Q,3) from the top left.

    Positive axial depth has shape (E,C,H,W,K). Signed IDs, visibility,
    alpha-test survival and layer bits broadcast to that shape. Camera masks,
    inclusive near/far and camera parameters broadcast over (E,C). Intrinsics
    are (fx,fy,cx,cy) in pixels from the image corner. cam_xmat is the 3x3
    camera-to-world rotation; the camera looks along -Z with +Y up.

    Order by depth, instance ID then primitive ID. Misses (including invalid
    queries) have both IDs -1, valid False and zero world position. Outputs
    have shape (E,Q), with a trailing xyz axis for world_pos.
    """
    depth = np.asarray(depth)
    nenv, ncam, height, width, slots = depth.shape
    dtype = depth.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 depth')
    queries = np.asarray(queries)
    if queries.ndim != 3 or queries.shape[::2] != (nenv, 3) or queries.dtype.kind not in 'iu':
        raise ValueError('expected integer (E,Q,3) queries')
    instances = np.broadcast_to(instance_id, depth.shape)
    primitives = np.broadcast_to(primitive_id, depth.shape)
    if instances.dtype.kind != 'i' or primitives.dtype.kind != 'i':
        raise ValueError('expected signed integer IDs')
    views = (nenv, ncam)
    calibration = np.broadcast_to(np.asarray(intrinsics, dtype), (*views, 4))
    if not np.isfinite(calibration).all() or np.any(calibration[..., :2] <= 0):
        raise ValueError('expected finite intrinsics and positive focal lengths')
    origin = np.broadcast_to(np.asarray(cam_xpos, dtype), (*views, 3))
    rotation = np.broadcast_to(np.asarray(cam_xmat, dtype), (*views, 3, 3))
    shape = queries.shape[:2]
    result = RenderPick(np.full(shape, -1, instances.dtype), np.full(shape, -1, primitives.dtype),
                        np.zeros(shape, bool), np.zeros((*shape, 3), dtype))
    camera, col, row = queries.transpose(2, 0, 1)
    inside = ((camera >= 0) & (camera < ncam) & (col >= 0) & (col < width) & (row >= 0) & (row < height))
    env, query = np.nonzero(inside)
    if not slots or not env.size:
        return result
    view = (env, camera[inside])
    pixel = (*view, row[inside], col[inside])
    distance = depth[pixel]
    ids, faces = instances[pixel], primitives[pixel]
    mask = np.broadcast_to(camera_layer, views)[view][:, None]
    layers = np.broadcast_to(instance_layer, depth.shape)[pixel]
    eligible = np.broadcast_to(np.asarray(visible, bool), depth.shape)[pixel]
    eligible &= np.broadcast_to(np.asarray(alpha_pass, bool), depth.shape)[pixel]
    eligible &= ((layers & mask) != 0) & (ids >= 0) & (faces >= 0)
    eligible &= np.isfinite(distance) & (distance > 0)
    eligible &= distance >= np.broadcast_to(np.asarray(near, dtype), views)[view][:, None]
    eligible &= distance <= np.broadcast_to(np.asarray(far, dtype), views)[view][:, None]
    order = np.lexsort((faces, ids, np.where(eligible, distance, np.inf)))
    hit = np.flatnonzero(eligible.any(axis=1))
    winner = (hit, order[hit, 0])
    dest = (env[hit], query[hit])
    selected = (env[hit], camera[dest])
    result.instance_id[dest] = ids[winner]
    result.primitive_id[dest] = faces[winner]
    result.valid[dest] = True
    fx, fy, cx, cy = calibration[selected].T
    right = (col[dest].astype(dtype) + .5 - cx) / fx
    up = (cy - row[dest].astype(dtype) - .5) / fy
    local = np.stack((right, up, -np.ones_like(up)), axis=-1) * distance[winner][:, None]
    result.world_pos[dest] = origin[selected] + np.einsum('nij,nj->ni', rotation[selected], local)
    return result
