"""World-space triplanar filtering of shared color and normal mip chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip


class TriplanarSample(NamedTuple):
    uv: np.ndarray
    weights: np.ndarray
    rgb: np.ndarray
    world_normal: np.ndarray
    sampled: np.ndarray
    applied: np.ndarray


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(length > 0, length, 1)


def _map_normal(encoded, geometric, side, orientation, weights, sampled):
    usable = sampled & np.isfinite(encoded).all(axis=-1)
    local = 2 * np.where(usable[..., None], encoded, 0.5) - 1
    usable &= np.any(local != 0, axis=-1) & (weights > 0)
    axes = np.eye(3, dtype=encoded.dtype)
    face = axes * side[..., None]
    tangent = axes[[1, 2, 0]] * side[..., None]
    bitangent = axes[[2, 0, 1]]
    offset = (local[..., :1] * tangent + local[..., 1:2] * bitangent) * orientation[..., None, None]
    target = geometric[..., None, :]
    projection = np.sum(offset * target, axis=-1, keepdims=True)
    rotated = offset - (face + target) * projection / (1 + np.abs(geometric)[..., None])
    mapped = _unit(rotated + local[..., 2:] * target)
    blended = np.sum(weights[..., None] * np.where(usable[..., None], mapped, target), axis=-2)
    applied = usable.any(axis=-1) & np.any(blended != 0, axis=-1)
    return np.where(applied[..., None], _unit(blended), geometric), applied


def sample_texture_triplanar(layout, textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid):
    """Sample mip chains at three repeated projections, ordered X, Y, Z.

    IDs, LOD and valid have shape (E,...); world position and geometric normal
    append 3. Scale (signed repeats per unit) and positive blend sharpness are
    scalar or per surface. UV pairs are (sign(nx)*y,z), (sign(ny)*z,x),
    (sign(nz)*x,y), scaled then wrapped before clamped mip filtering. Zero
    components use the positive face. Weights are proportional to |n|^sharpness.

    Decode 2*RGB-1 in each signed projection frame, rotate its pole onto the
    geometric normal by the shortest arc, then blend unit vectors and normalize.
    Missing color returns black/False; missing or unusable normals fall back
    to the geometric direction. Invalid surfaces return zeros and false flags.
    """
    shape = valid.shape
    if not shape or position.shape != (*shape, 3) or normal.shape != position.shape:
        raise ValueError("expected world vectors per surface")
    if any(field.shape != shape for field in (texid, normal_texid, lod)):
        raise ValueError("expected texture IDs and LOD per surface")
    if valid.dtype != np.bool_ or position.dtype not in (np.float32, np.float64) or not (
        normal.dtype == position.dtype == lod.dtype
    ):
        raise TypeError("expected boolean valid and matching float32 or float64 inputs")
    scale, sharpness = (np.asarray(value, dtype=position.dtype) for value in (scale, sharpness))
    if scale.shape not in ((), shape) or sharpness.shape not in ((), shape):
        raise ValueError("expected scalar or per-surface scale and sharpness")

    active = valid & np.isfinite(normal).all(axis=-1) & np.any(normal != 0, axis=-1)
    active &= np.isfinite(lod) & np.isfinite(sharpness) & (sharpness > 0) & (scale != 0)
    with np.errstate(over='ignore', invalid='ignore'):
        scaled = position * scale[..., None]
    active &= np.isfinite(scaled).all(axis=-1)
    coords = np.where(active[..., None], scaled, 0)
    side = np.where(normal < 0, -1, 1).astype(position.dtype)
    uv = np.stack((side * coords[..., [1, 2, 0]], coords[..., [2, 0, 1]]), axis=-1) % 1
    direction = np.where(active[..., None], normal, 0)
    direction /= np.where(active, np.max(np.abs(direction), axis=-1), 1)[..., None]
    powers = np.abs(direction) ** np.where(active, sharpness, 1)[..., None]
    weights = powers / np.where(active, powers.sum(axis=-1), 1)[..., None]

    def sample(ids):
        index, level, mask = np.broadcast_arrays(ids[..., None], lod[..., None], weights > 0)
        return sample_texture_mip(layout, textures, index, uv, level, mask)

    colors, sampled = sample(texid)
    rgb = np.sum(colors * weights[..., None], axis=-2)
    encoded, fetched = sample(normal_texid)
    orientation = np.where(scale < 0, -1, 1).astype(position.dtype)
    world, applied = _map_normal(encoded, _unit(direction), side, orientation, weights, fetched)
    return TriplanarSample(uv, weights, rgb, world, sampled.any(axis=-1), applied)
