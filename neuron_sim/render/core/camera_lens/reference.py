"""NumPy world-point projection and world-space unit rays."""

import numpy as np

from neuron_sim.render.core.camera_lens.host import bind, cameras
from neuron_sim.render.core.camera_lens.static import BINDING as BINDING


def project(m, d, points, lenses=None):
    query = bind(m, d, points=points)
    with np.errstate(invalid='ignore', divide='ignore'):
        local = (query.points - d.cam_xpos[:, :, None]) @ d.cam_xmat
        for index, cam in enumerate(cameras(m, lenses)):
            vectors = local[:, index]
            depth = -vectors[..., 2]
            denom = depth
            if cam.xi:
                denom = depth + cam.xi * np.linalg.norm(vectors, axis=-1)
            size = np.array([cam.width, cam.height], dtype=d.dtype)
            delta = vectors[..., :2] * (cam.focal / denom)[..., None]
            delta[..., 1] *= -1
            valid = (denom > 0) & (depth >= 0) & np.isfinite(vectors).all(-1)
            if not cam.xi:
                bounds = depth[..., None] * (size / (2 * cam.focal))
                valid &= (abs(vectors[..., :2]) <= bounds).all(-1)
                np.clip(delta, -size / 2, size / 2, out=delta)
            query.valid[:, index] = valid
            query.pixels[:, index] = np.where(valid[..., None], delta + (size - 1) / 2, 0)
    return query


def rays(m, d, pixels, lenses=None):
    query = bind(m, d, pixels=pixels)
    for index, cam in enumerate(cameras(m, lenses)):
        size = np.array([cam.width, cam.height], dtype=d.dtype)
        sample = query.pixels[:, index]
        valid = ((sample >= -.5) & (sample <= size - .5)).all(-1)
        valid &= np.isfinite(d.cam_xpos[:, index]).all(-1)[:, None]
        delta = np.where(valid[..., None], sample - (size - 1) / 2, 0)
        if cam.xi:
            radial = np.sum(delta**2, axis=-1)
            limit = (min(size) / 2)**2
            valid &= radial <= limit
        uv = delta / cam.focal
        uv[..., 1] *= -1
        radius = np.sum(uv**2, axis=-1, keepdims=True)
        scale = (cam.xi + np.sqrt(1 + (1 - cam.xi**2) * radius)) / (1 + radius)
        axial = cam.xi - scale
        if cam.xi:
            axial[radial == limit] = 0
            axial[radial == 0] = -1
        local = np.concatenate((uv * scale, axial), axis=-1)
        world = local @ d.cam_xmat[:, index].swapaxes(-2, -1)
        valid &= np.isfinite(world).all(-1)
        query.valid[:, index] = valid
        query.ray_pnt[:, index] = np.where(valid[..., None], d.cam_xpos[:, index, None], 0)
        query.ray_vec[:, index] = np.where(valid[..., None], world, 0)
    return query
