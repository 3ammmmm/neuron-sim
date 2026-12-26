"""Projector patterns on direct lighting."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.lighting.shadow_filter.reference import ShadowFilter
from neuron_sim.render.lighting.spotlight_shading.reference import spotlight_shading


class ProjectorLight(NamedTuple):
    clip: np.ndarray
    projected: np.ndarray
    uv: np.ndarray
    texel_rc: np.ndarray
    weights: np.ndarray
    pattern_rgb: np.ndarray
    shadow: ShadowFilter
    per_light: np.ndarray
    rgb: np.ndarray


def _pattern(texture, uv, projected):
    count, height, width, _ = texture.shape
    position = uv * np.array([width, height], uv.dtype) - 0.5
    origin = np.floor(position)
    horizontal, vertical = np.moveaxis(position - origin, -1, 0)
    col, row = np.moveaxis(origin.astype(np.intp), -1, 0)
    rows = np.clip(row[..., None] + [0, 0, 1, 1], 0, height - 1)
    cols = np.clip(col[..., None] + [0, 1, 0, 1], 0, width - 1)
    weights = np.stack(((1 - horizontal) * (1 - vertical), horizontal * (1 - vertical),
                        (1 - horizontal) * vertical, horizontal * vertical), axis=-1)
    weights = np.where(projected[..., None], weights, 0)
    taps = texture[np.arange(count)[:, None], rows, cols].astype(uv.dtype, copy=False)
    if texture.dtype == np.uint8:
        taps = taps / 255
    color = np.sum(np.where(weights[..., None] > 0, taps, 0) * weights[..., None], axis=-2)
    indices = np.where(projected[..., None, None], np.stack((rows, cols), axis=-1), -1)
    return indices, weights, color


def projector_light(
    pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_xmat,
    light_projection, light_diffuse, light_specular, texture, depth, bias=0, light_valid=True,
):
    """Modulate spotlight_shading direct RGB by a bilinear projector pattern.

    Surface fields follow spotlight_shading. Local-to-world rotations (E,L,3,3)
    emit along -Z. Local projections (E,L,4,4) or (L,4,4) use inclusive
    [-w,w] clip planes. Shared (L,H,W,3) float or uint8 patterns start at
    top left. TL/TR/BL/BR taps clamp to edges, independently of shadow size.
    Fields append a lamp axis to valid before components, except summed rgb.
    shadow is the raw PCF query; projected additionally excludes the eye
    plane and points behind the lamp, even for orthographic projections.
    """
    if light_xpos.ndim != 3 or light_xpos.shape[-1] != 3 or light_xmat.shape != (*light_xpos.shape, 3):
        raise ValueError('expected poses (E,L,3) and (E,L,3,3)')
    lights = light_xpos.shape[:2]
    if light_projection.shape not in ((*lights, 4, 4), (lights[1], 4, 4)):
        raise ValueError('expected one projection per light')
    if light_xmat.dtype != pnt.dtype or light_projection.dtype != pnt.dtype:
        raise TypeError('expected shared pose and projection precision')
    if texture.ndim != 4 or texture.shape[0] != lights[1] or texture.shape[-1] != 3 or min(texture.shape[1:3]) == 0:
        raise ValueError('expected nonempty RGB pattern per light')
    if texture.dtype != np.uint8 and texture.dtype.kind != 'f':
        raise TypeError('expected floating or uint8 patterns')

    light_view = np.zeros((*lights, 4, 4), pnt.dtype)
    light_view[..., :3, :3] = light_xmat.swapaxes(-1, -2)
    light_view[..., :3, 3] = -np.einsum('elji,elj->eli', light_xmat, light_xpos)
    light_view[..., 3, 3] = 1
    matrix = light_projection @ light_view
    direct = spotlight_shading(
        pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess,
        light_xpos=light_xpos, light_xdir=-light_xmat[..., :, 2], light_diffuse=light_diffuse,
        light_specular=light_specular, inner_angle=90, outer_angle=90, light_matrix=matrix,
        depth=depth, bias=bias, light_valid=light_valid,
    )
    world = np.concatenate((pnt, np.ones((*valid.shape, 1), pnt.dtype)), axis=-1)
    clip = np.einsum('e...j,elij->e...li', world, matrix)
    local_z = np.einsum('e...j,elj->e...l', world, light_view[..., 2, :])
    projected = direct.shadow.projected & (local_z < 0)
    xy = np.divide(clip[..., :2], clip[..., 3:], out=np.zeros_like(clip[..., :2]), where=projected[..., None])
    uv = np.where(projected[..., None], (1 + xy * np.array([1, -1], pnt.dtype)) * 0.5, 0)
    indices, weights, pattern = _pattern(texture, uv, projected)
    per_light = np.where(projected[..., None], direct.per_light * pattern, 0)
    return ProjectorLight(clip, projected, uv, indices, weights, pattern, direct.shadow, per_light, per_light.sum(-2))
