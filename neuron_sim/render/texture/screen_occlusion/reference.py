"""Screen-space ambient occlusion for pinhole rasters."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import normalize, normalize_with_norm


class ScreenOcclusion(NamedTuple):
    raw: np.ndarray
    filtered: np.ndarray
    valid_count: np.ndarray


def _filter(raw, depth, normal, active, radius):
    total = np.zeros_like(raw)
    weights = np.zeros_like(raw)
    height, width = raw.shape[-2:]
    for vertical in (-1, 0, 1):
        for horizontal in (-1, 0, 1):
            rows = slice(max(0, -vertical), height - max(0, vertical))
            cols = slice(max(0, -horizontal), width - max(0, horizontal))
            center = np.s_[:, :, rows, cols]
            neighbor = np.s_[:, :, rows.start+vertical:rows.stop+vertical, cols.start+horizontal:cols.stop+horizontal]
            aligned = np.sum(normal[center] * normal[neighbor], axis=-1) >= .8
            close = np.abs(depth[center] - depth[neighbor]) <= radius / 4
            keep = active[center] & active[neighbor] & aligned & close
            weight = keep.astype(raw.dtype) * (2 - abs(vertical)) * (2 - abs(horizontal))
            total[center] += weight * raw[neighbor]
            weights[center] += weight
    return np.divide(total, weights, out=np.zeros_like(raw), where=weights > 0)


def screen_occlusion(raster_depth, raster_normal, cam_fovy, cam_xmat, *, radius=1., bias=.01):
    """Return occluded fractions and tap counts shaped (E,C,H,W) in raster order.

    Positive axial depth, world normals (...,3), vertical FOV (C,) in degrees
    and camera-to-world rotations (E,C,3,3). Radius and bias use scene units.
    Three fourfold rings sample the view-space normal hemisphere. Count each
    front-facing, in-frame projection onto positive finite depth, even repeats.
    Blockers must precede the probe and rise above the tangent plane by bias;
    their contribution falls linearly to zero at radius. A 3x3 binomial filter
    rejects depth jumps over radius/4 and normal cosines below .8. Invalid
    receivers and pixels without valid taps stay zero in both outputs.
    """
    dtype = raster_depth.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 raster depth')
    nenv, ncam, height, width = raster_depth.shape
    if not height or not width or raster_normal.shape != (*raster_depth.shape, 3):
        raise ValueError('expected nonempty depth maps and matching world normals')
    fovy = np.asarray(cam_fovy, dtype)
    rotation = np.asarray(cam_xmat, dtype)
    if rotation.shape != (nenv, ncam, 3, 3) or fovy.shape != (ncam,) or not np.all((fovy > 0) & (fovy < 180)):
        raise ValueError('expected one rotation per view and 0 < cam_fovy < 180 per camera')
    radius, bias = dtype.type(radius), dtype.type(bias)
    if not (0 < radius < np.inf and 0 <= bias < np.inf):
        raise ValueError('expected finite positive radius and finite nonnegative bias')

    pitch = (2 * np.tan(np.deg2rad(fovy) / 2) / height)[None, :, None, None]
    depth = np.where(np.isfinite(raster_depth) & (raster_depth > 0), raster_depth, 0)
    right = (np.arange(width, dtype=dtype) + .5 - width / 2) * pitch
    up = (height / 2 - np.arange(height, dtype=dtype)[:, None] - .5) * pitch
    position = np.stack((depth * right, depth * up, -depth), axis=-1)
    world = np.asarray(raster_normal, dtype)
    world = np.where(np.isfinite(world).all(axis=-1, keepdims=True), world, 0)
    normal, length = normalize_with_norm(np.einsum('ecij,echwi->echwj', rotation, world))
    valid = (depth > 0) & (length >= 1e-15)
    axis = np.where((np.abs(normal[..., 2]) < .9)[..., None], (0, 0, 1), (0, 1, 0)).astype(dtype)
    tangent = normalize(np.cross(axis, normal))
    bitangent = np.cross(normal, tangent)

    env = np.arange(nenv)[:, None, None, None]
    camera = np.arange(ncam)[:, None, None]
    total = np.zeros_like(depth)
    count = np.zeros(depth.shape, np.int32)
    for along, across, rise in ((.3, 0., .25), (.43, .43, .32), (.88, 0., .12)):
        for _ in range(4):
            probe = position + radius * (along * tangent + across * bitangent + rise * normal)
            along, across = -across, along
            axial = -probe[..., 2]
            scale = np.where(axial > 0, axial, 1) * pitch
            col = width / 2 + probe[..., 0] / scale
            row = height / 2 - probe[..., 1] / scale
            inside = valid & (axial > 0) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
            index = (env, camera, np.where(inside, row, 0).astype(np.intp), np.where(inside, col, 0).astype(np.intp))
            sampled = depth[index]
            usable = inside & (sampled > 0)
            count += usable
            delta = position[index] - position
            blocked = usable & (sampled + bias < axial) & (np.sum(delta * normal, axis=-1) > bias)
            weight = np.maximum(0, 1 - np.linalg.norm(delta, axis=-1) / radius)
            total += np.where(blocked, weight, 0)
    raw = total / np.maximum(count, 1).astype(dtype)
    return ScreenOcclusion(raw, _filter(raw, depth, normal, count > 0, radius), count)
