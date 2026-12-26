"""Reduce material layers in a shared tangent frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.texture.normal_texture_frame.reference import _unit
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip


class MaterialBlend(NamedTuple):
    weights: np.ndarray
    rgb: np.ndarray
    roughness: np.ndarray
    world_normal: np.ndarray
    valid: np.ndarray


def run(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, *, uv=None):
    """Blend linear RGB, scalar roughness and decoded tangent-space directions.

    For valid (E,...), append L for layer_valid, roughness and sampled
    weight_texture, then 3 for rgb and local_normal. With uv (E,...,2),
    weight_texture is instead a shared (H,W,3) RGB map for three layers.
    The three per-pixel frame axes may be scaled or mirrored, but orthogonal.

    Ignore missing/nonfinite layers and nonpositive or nonfinite weights.
    With no positive weight use the first usable layer. Zero directions,
    cancellation or missing tangent axes give the geometric normal. Misses,
    absent materials or unusable geometric normals give zeros and False.
    """
    shape = valid.shape
    layers = layer_valid.shape
    if not shape or layers[:-1] != shape or roughness.shape != layers:
        raise ValueError('expected layer scalars (E,...,L)')
    if rgb.shape != (*layers, 3) or local_normal.shape != rgb.shape:
        raise ValueError('expected a color and normal triple per layer')
    axes = tangent, bitangent, normal
    if any(axis.shape != (*shape, 3) for axis in axes):
        raise ValueError('expected a tangent frame per pixel')
    if valid.dtype != np.bool_ or layer_valid.dtype != np.bool_:
        raise TypeError('expected boolean pixel and layer masks')
    if uv is not None:
        layout = [[weight_texture.shape[:2]]]
        weight_texture, sampled = sample_texture_mip(
            layout, [[weight_texture]], np.zeros(shape, np.intp), uv, np.zeros(shape, rgb.dtype), valid)
        valid = valid & sampled
    if weight_texture.shape != layers:
        raise ValueError('expected one weight per layer')
    fields = (roughness, local_normal, weight_texture, *axes)
    if rgb.dtype not in (np.float32, np.float64) or any(field.dtype != rgb.dtype for field in fields):
        raise TypeError('expected matching float32 or float64 precision')

    hit = valid & np.isfinite(normal).all(-1) & np.any(normal != 0, axis=-1)
    usable = hit[..., None] & layer_valid & np.isfinite(roughness)
    usable &= np.isfinite(rgb).all(-1) & np.isfinite(local_normal).all(-1)
    active = usable & np.isfinite(weight_texture) & (weight_texture > 0)
    raw = np.where(active, weight_texture, 0)
    peak = raw.max(axis=-1, keepdims=True, initial=0)
    first = usable & (usable.cumsum(axis=-1) == 1)
    scaled = np.divide(raw, peak, out=first.astype(rgb.dtype), where=peak > 0)
    total = scaled.sum(axis=-1, keepdims=True)
    weights = scaled / np.where(total > 0, total, 1)

    color = (weights[..., None] * np.where(usable[..., None], rgb, 0)).sum(axis=-2)
    surface = (weights * np.where(usable, roughness, 0)).sum(axis=-1)
    directions = _unit(np.where(usable[..., None], local_normal, 0))
    directions[..., 2] = np.where(np.any(directions, axis=-1), directions[..., 2], 1)
    local = (weights[..., None] * directions).sum(axis=-2)
    present = usable.any(axis=-1)
    geometric = _unit(np.where(present[..., None], normal, 0))
    mapped = present & (np.linalg.norm(local, axis=-1) > np.finfo(rgb.dtype).eps)
    for axis in (tangent, bitangent):
        mapped &= np.isfinite(axis).all(-1) & np.any(axis != 0, axis=-1)
    along_u = _unit(np.where(mapped[..., None], tangent, 0))
    along_v = _unit(np.where(mapped[..., None], bitangent, 0))
    world = along_u * local[..., :1] + along_v * local[..., 1:2] + geometric * local[..., 2:]
    return MaterialBlend(weights, color, surface, np.where(mapped[..., None], _unit(world), geometric), present)
