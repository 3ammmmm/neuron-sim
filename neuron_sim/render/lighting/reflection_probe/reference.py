"""Box-projected local reflections from shared RGB cubemaps."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.lighting.point_shadow.reference import _address
from neuron_sim.render.texture.texture_mip_sample.reference import _bilinear


class ReflectionProbe(NamedTuple):
    reflected: np.ndarray
    local_hit: np.ndarray
    direction: np.ndarray
    face: np.ndarray
    uv: np.ndarray
    weight: np.ndarray
    rgb: np.ndarray
    sampled: np.ndarray


def _unit(vector):
    scale = np.max(np.abs(vector), axis=-1, keepdims=True)
    usable = np.isfinite(scale) & (scale > 0)
    scaled = np.divide(vector, scale, out=np.zeros_like(vector), where=usable)
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(usable, length, 1), usable[..., 0]


def reflection_probe(pnt, normal, view, valid, probe_xpos, probe_xmat, size, capture, blend,
                     cubemaps, fallback, *, map_valid=True):
    """Return world reflection, per-probe diagnostics and linear RGB.

    World vectors (E,...,3) share float precision; view points to the eye.
    valid is (E,...). Probe centers, local half sizes and local capture offsets
    are (P,3), local-to-world matrices (P,3,3); each may prepend E. Blend
    widths in world units and map_valid broadcast to (E,P). Shared cubemaps
    are (P,6,N,N,3), float or uint8, in point_shadow local face/UV order.
    Bilinear filtering clamps to the selected face. Nonfinite filtered RGB
    invalidates that sample. Per-probe fields append P before components.

    The surface point selects the closed box. Its nearest wall distance
    ramps influence from zero to one over blend (zero width: hard edge).
    The exit minus capture gives the local unit lookup direction. Divide
    usable weights by max(1,sum); fallback RGB fills the remainder. Unused
    probes have zero diagnostics and face -1. Invalid surfaces give black.
    """
    shape, dtype = valid.shape, pnt.dtype
    if not shape or any(field.shape != (*shape, 3) for field in (pnt, normal, view)):
        raise ValueError('expected (E,...) mask and matching world vectors')
    if dtype not in (np.float32, np.float64) or normal.dtype != dtype or view.dtype != dtype:
        raise TypeError('world vectors must share float32 or float64 precision')
    if valid.dtype != bool or np.asarray(map_valid).dtype != bool:
        raise TypeError('expected boolean surface and map masks')
    if cubemaps.ndim != 5 or cubemaps.shape[1] != 6 or cubemaps.shape[-1] != 3:
        raise ValueError('expected (P,6,N,N,3) cubemaps')
    if not cubemaps.shape[2] or cubemaps.shape[2] != cubemaps.shape[3]:
        raise ValueError('expected nonempty square faces')
    if cubemaps.dtype.kind != 'f' and cubemaps.dtype != np.uint8:
        raise TypeError('expected float or uint8 RGB')
    count = len(cubemaps)
    layout = (shape[0],) + (1,) * (len(shape) - 1) + (count,)

    def probes(value, *tail):
        value = np.asarray(value, dtype)
        if tail and value.shape not in ((count, *tail), (shape[0], count, *tail), (1, count, *tail)):
            raise ValueError('expected one transform, size and capture per probe')
        field = np.broadcast_to(value, (shape[0], count, *tail))
        return field.reshape(*layout, *tail)

    center, extent, offset = (probes(value, 3) for value in (probe_xpos, size, capture))
    rotation = probes(probe_xmat, 3, 3)
    width = probes(blend)
    enabled = np.broadcast_to(map_valid, (shape[0], count)).reshape(layout)
    surface, normal_ok = _unit(normal)
    eye, view_ok = _unit(view)
    active = valid & normal_ok & view_ok & np.isfinite(pnt).all(axis=-1)
    reflected = 2 * np.sum(surface * eye, axis=-1, keepdims=True) * surface - eye
    reflected = np.where(active[..., None], reflected, 0)

    with np.errstate(invalid='ignore', over='ignore'):
        local = np.einsum('...i,...ij->...j', pnt[..., None, :] - center, rotation)
        ray = np.einsum('...i,...ij->...j', reflected[..., None, :], rotation)
        margin = np.min(extent - np.abs(local), axis=-1)
        inside = active[..., None] & enabled & (margin >= 0) & (extent > 0).all(axis=-1)
        inside &= np.isfinite(extent).all(axis=-1) & np.isfinite(width) & (width >= 0)
        fade = np.minimum(margin / np.where(width > 0, width, 1), 1)
        influence = np.where(inside, np.where(width > 0, fade, 1), 0)
        delta = np.where(ray < 0, -extent, extent) - local
        times = np.divide(delta, ray, where=ray != 0, out=np.full_like(ray, np.inf))
        hit = local + np.min(times, axis=-1, keepdims=True) * ray
        direction, usable = _unit(hit - offset)
    face, uv, _ = _address(direction)
    usable &= influence > 0
    colors = np.zeros_like(direction)
    for index, cube in enumerate(cubemaps):
        for side, texture in enumerate(cube):
            pixels = usable[..., index] & (face[..., index] == side)
            if np.any(pixels):
                with np.errstate(invalid='ignore', over='ignore'):
                    colors[..., index, :][pixels] = _bilinear(texture, uv[..., index, :][pixels])
    usable &= np.isfinite(colors).all(axis=-1)
    influence = np.where(usable, influence, 0)
    total = influence.sum(axis=-1, keepdims=True)
    weight = influence / np.maximum(total, 1)
    rgb = np.sum(weight[..., None] * np.where(usable[..., None], colors, 0), axis=-2)
    background = np.broadcast_to(np.asarray(fallback, dtype), pnt.shape)
    rgb += np.maximum(1 - total, 0) * np.where((total < 1) & active[..., None], background, 0)
    return ReflectionProbe(
        reflected, np.where(usable[..., None], hit, 0), np.where(usable[..., None], direction, 0),
        np.where(usable, face, -1), np.where(usable[..., None], uv, 0), weight, rgb, total[..., 0] > 0,
    )
