"""World-space spotlights on supplied surface records."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.material_lighting.reference import _unit
from neuron_sim.render.lighting.shadow_filter.reference import ShadowFilter, shadow_filter


class SpotlightShading(NamedTuple):
    angular: np.ndarray
    shadow: ShadowFilter
    per_light: np.ndarray
    rgb: np.ndarray


def spotlight_shading(
    pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_xdir,
    light_diffuse, light_specular, inner_angle, outer_angle, light_matrix, depth, bias=0, light_valid=True,
):
    """Return angular weights, independent PCF diagnostics and linear direct RGB.

    For valid (E,...), world points, normals, surface-to-eye vectors and
    albedo append 3 components; material scalars match valid. Light poses
    are (E,L,3), emitted directions point away from lights, colors (L,3).
    Half angles in degrees broadcast to (E,L): smoothstep in cosine space,
    or an inclusive hard cutoff for equal angles. Projection, depth, bias
    and switches follow shadow_filter. Angular and shadow fields append L;
    per_light appends (L,3) and rgb sums over L without clipping.
    """
    shape = valid.shape
    if not shape or any(field.shape != (*shape, 3) for field in (pnt, normal, view, base_rgb)):
        raise ValueError('expected world vectors and RGB per surface')
    if mat_specular.shape != shape or mat_shininess.shape != shape:
        raise ValueError('expected material coefficients per surface')
    if light_xpos.ndim != 3 or light_xpos.shape[0] != shape[0] or light_xpos.shape[-1] != 3:
        raise ValueError('expected light_xpos (E,L,3)')
    lights = light_xpos.shape[:2]
    if light_xdir.shape != light_xpos.shape or depth.ndim < 3 or depth.shape[-3] != lights[1]:
        raise ValueError('expected matching light poses and depth layers')
    if any(color.shape != (lights[1], 3) for color in (light_diffuse, light_specular)):
        raise ValueError('expected one RGB pair per light')
    fields = (normal, view, base_rgb, mat_specular, mat_shininess, light_xpos, light_xdir,
              light_diffuse, light_specular)
    if any(field.dtype != pnt.dtype for field in fields):
        raise TypeError('expected shared surface and light precision')
    active = np.broadcast_to(light_valid, lights)
    shadow = shadow_filter(pnt, light_matrix, depth, bias, valid, light_valid=active)
    inner, outer = (np.broadcast_to(np.asarray(angle, pnt.dtype), lights) for angle in (inner_angle, outer_angle))
    if np.any(active & ~((0 <= inner) & (inner <= outer) & (outer <= 90))):
        raise ValueError('expected 0 <= inner_angle <= outer_angle <= 90 degrees')

    layout = (shape[0],) + (1,) * (valid.ndim - 1) + (lights[1],)
    enabled = valid[..., None] & active.reshape(layout)
    axis, axis_length = _unit(np.where(active[..., None], light_xdir, 0))
    source = np.where(active[..., None], light_xpos, 0).reshape(*layout, 3)
    toward, distance = _unit(source - np.where(valid[..., None], pnt, 0)[..., None, :])
    cosine = -np.sum(toward * axis.reshape(*layout, 3), axis=-1).clip(-1, 1)

    def limit(angle):
        radians = np.deg2rad(np.where(active, angle, 0))
        return np.where(angle == 90, 0, np.cos(radians)).reshape(layout)

    edge = limit(outer)
    span = limit(inner) - edge
    fraction = np.divide(cosine - edge, span, out=np.zeros_like(cosine), where=span > 0).clip(0, 1)
    smooth = fraction * fraction * (3 - 2 * fraction)
    angular = np.where(span > 0, smooth, cosine >= edge)
    angular = np.where(enabled & (distance > 0) & (axis_length.reshape(layout) > 0), angular, 0)

    hit = valid[..., None]
    unit_normal, _ = _unit(np.where(hit, normal, 0))
    eye, eye_length = _unit(np.where(hit, view, 0))
    halfway, half_length = _unit(eye[..., None, :] + toward)
    lambert = np.sum(unit_normal[..., None, :] * toward, axis=-1).clip(0, 1)
    highlight = np.sum(unit_normal[..., None, :] * halfway, axis=-1).clip(0, 1)
    strength = np.where(valid, mat_specular, 0)[..., None]
    power = 128 * np.where(valid, mat_shininess, 0)[..., None]
    specular = np.where((eye_length[..., None] > 0) & (half_length > 0), strength * highlight**power, 0)
    diffuse = np.where(hit, base_rgb, 0)[..., None, :] * light_diffuse * lambert[..., None]
    weight = angular * shadow.visibility
    direct = diffuse + light_specular * specular[..., None]
    per_light = np.where(((lambert > 0) & (weight > 0))[..., None], direct * weight[..., None], 0)
    return SpotlightShading(angular, shadow, per_light, per_light.sum(axis=-2))
