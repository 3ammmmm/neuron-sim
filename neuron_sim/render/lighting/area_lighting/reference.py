"""Direct lighting from one-sided rectangular emitters in world space."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.material_lighting.reference import _unit


class AreaLighting(NamedTuple):
    sample_pos: np.ndarray
    area_weight: np.ndarray
    incoming: np.ndarray
    surface_cos: np.ndarray
    emitter_cos: np.ndarray
    attenuation: np.ndarray
    per_light: np.ndarray
    rgb: np.ndarray


def area_lighting(
    pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_u, light_v,
    light_diffuse, light_specular, pattern, visibility, light_valid=True,
):
    """Integrate linear diffuse and Blinn responses without ambient or clipping.

    Surface vectors and RGB append 3 to valid (E,...); scalar materials
    match valid. Centers and perpendicular half-edges are (E,L,3), with
    U cross V pointing out. RGB radiances are (L,3), switches broadcast
    to (E,L). Each fixed (S,2) pattern row in [-1,1]² gets equal area.
    Positions and weights use (E,L,S) with a trailing 3 for positions.
    Visibility (0 blocked, 1 clear), both cosines and inverse squared
    distance use (E,...,L,S); incoming appends 3 and points to the sample.
    per_light and rgb append (L,3) and (3,) respectively to valid.shape.
    """
    shape = valid.shape
    vectors = (pnt, normal, view, base_rgb)
    if not shape or any(field.shape != (*shape, 3) for field in vectors):
        raise ValueError('expected vectors per surface')
    if mat_specular.shape != shape or mat_shininess.shape != shape:
        raise ValueError('expected scalar material coefficients per surface')
    if light_xpos.ndim != 3 or light_xpos.shape[::2] != (shape[0], 3):
        raise ValueError('expected light_xpos (E,L,3)')
    lights = light_xpos.shape[:2]
    if light_u.shape != light_xpos.shape or light_v.shape != light_xpos.shape:
        raise ValueError('expected two half-edges per light pose')
    if any(color.shape != (lights[1], 3) for color in (light_diffuse, light_specular)):
        raise ValueError('expected RGB radiances per light')
    if pattern.ndim != 2 or pattern.shape[1] != 2 or not np.all(np.abs(pattern) <= 1):
        raise ValueError('expected pattern (S,2) in [-1,1]')
    samples = pattern.shape[0]
    if visibility.shape != (*shape, lights[1], samples):
        raise ValueError('expected visibility per surface, light and sample')
    fields = (*vectors, mat_specular, mat_shininess, light_xpos, light_u, light_v,
              light_diffuse, light_specular, pattern)
    if pnt.dtype not in (np.float32, np.float64) or any(field.dtype != pnt.dtype for field in fields):
        raise TypeError('expected shared float32 or float64 precision')
    active = np.broadcast_to(light_valid, lights)
    if valid.dtype != bool or active.dtype != bool:
        raise TypeError('expected boolean surface and light masks')

    center, axis_u, axis_v = (np.where(active[..., None], field, 0) for field in (light_xpos, light_u, light_v))
    emitter, quarter_area = _unit(np.cross(axis_u, axis_v))
    sample_pos = (center[..., None, :] + pattern[:, :1] * axis_u[..., None, :]
                  + pattern[:, 1:] * axis_v[..., None, :])
    area_weight = np.broadcast_to(4 * quarter_area[..., None] / max(samples, 1), sample_pos.shape[:-1])

    layout = (shape[0],) + (1,) * (valid.ndim - 1) + (lights[1], 1)
    enabled = valid[..., None, None] & (quarter_area > 0).reshape(layout)
    point, surface, eye, albedo = (np.where(valid[..., None], field, 0)[..., None, None, :] for field in vectors)
    delta = sample_pos.reshape(*layout[:-1], samples, 3) - point
    incoming, distance = _unit(np.where(enabled[..., None], delta, 0))
    attenuation = np.divide(1, distance**2, out=np.zeros_like(distance), where=distance > 0)
    surface, _ = _unit(surface)
    surface_cos = np.sum(surface * incoming, axis=-1).clip(0, 1)
    emitter_cos = -np.sum(emitter.reshape(*layout, 3) * incoming, axis=-1).clip(-1, 0)
    visible = np.where(enabled, visibility.astype(pnt.dtype, copy=False), 0)
    weight = area_weight.reshape(*layout[:-1], samples) * visible * attenuation * emitter_cos * surface_cos

    eye, eye_length = _unit(eye)
    halfway, half_length = _unit(eye + incoming)
    highlight = np.sum(surface * halfway, axis=-1).clip(0, 1)
    power = 128 * np.where(valid, mat_shininess, 0)[..., None, None]
    strength = np.where(valid, mat_specular, 0)[..., None, None]
    specular = np.where((eye_length > 0) & (half_length > 0), strength * highlight**power, 0)
    response = albedo * light_diffuse[:, None, :] + specular[..., None] * light_specular[:, None, :]
    per_light = np.where((weight > 0)[..., None], response * weight[..., None], 0).sum(axis=-2)
    return AreaLighting(sample_pos, area_weight, incoming, surface_cos, emitter_cos, attenuation,
                        per_light, per_light.sum(axis=-2))
