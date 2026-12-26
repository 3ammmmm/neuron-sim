"""Linear world-space material lighting from sampled surfaces and shadows."""

import numpy as np

from neuron_sim.render.core.lighting_diffuse.reference import _DIRECTIONAL, _POINT, _SPOT


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, length, out=np.zeros_like(vector), where=length > 0), length[..., 0]


def material_lighting(
    position, normal, view, valid, base_rgb, mat_specular, mat_shininess, texture_rgb, sampled, visibility,
    *, ambient, light_xpos, light_xdir, light_type, light_active, light_diffuse, light_specular,
    light_attenuation=None, light_cutoff=None, light_exponent=None,
):
    """Return unclipped linear RGB and a copy of the surface hit mask.

    For boolean valid (E,...), unit normals, surface-to-camera vectors,
    positions and RGB samples append 3 components. sampled and scalar
    material fields match valid. Visibility appends L in lighting_diffuse
    order; use shadow_filter.visibility directly. Light poses are (E,L,3),
    model fields (L,) or (L,3), and ambient is a single RGB irradiance.

    Texture modulates base color for ambient and Lambert only. Direct light
    uses lighting_diffuse attenuation and Blinn highlights (128 * shininess).
    A zero view or undefined half vector gives no highlight.
    """
    shape, count = valid.shape, len(light_type)
    vectors = (position, normal, view, base_rgb, texture_rgb)
    if not shape or any(field.shape != (*shape, 3) for field in vectors):
        raise ValueError("expected three components per surface")
    if any(field.shape != shape for field in (sampled, mat_specular, mat_shininess)):
        raise ValueError("expected one sample bit and material coefficient pair per surface")
    if visibility.shape != (*shape, count):
        raise ValueError("expected one visibility per surface and light")
    scalars = (light_type, light_active, light_cutoff, light_exponent)
    if any(field.shape != (count,) for field in scalars if field is not None):
        raise ValueError("expected one type, switch, cutoff and exponent per light")
    if any(field.shape != (shape[0], count, 3) for field in (light_xpos, light_xdir)):
        raise ValueError("expected light poses (E,L,3)")
    triples = (light_diffuse, light_specular, light_attenuation)
    if any(field.shape != (count, 3) for field in triples if field is not None) or ambient.shape != (3,):
        raise ValueError("expected RGB light colors, attenuation triples and one ambient RGB")
    if any(field.dtype != np.bool_ for field in (valid, sampled, light_active)):
        raise TypeError("expected boolean masks")
    fields = (*vectors, mat_specular, mat_shininess, ambient, light_xpos, light_xdir, *triples,
              light_cutoff, light_exponent)
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields if field is not None):
        raise TypeError("expected shared float32 or float64 precision")
    if visibility.dtype not in (dtype, np.bool_):
        raise TypeError("expected boolean visibility or weights in surface precision")

    hit = valid[..., None]
    position = np.where(hit, position, 0)
    normal = np.where(hit, normal, 0)
    eye, eye_length = _unit(np.where(hit, view, 0))
    albedo = np.where(hit, base_rgb, 0) * np.where((valid & sampled)[..., None], texture_rgb, 1)
    strength = np.where(valid, mat_specular, 0)
    power = 128 * np.where(valid, mat_shininess, 0)
    rgb = albedo * ambient
    pose = (shape[0],) + (1,) * (valid.ndim - 1) + (3,)
    for index, kind in enumerate(light_type):
        if kind not in (_DIRECTIONAL, _POINT, _SPOT):
            raise NotImplementedError(f"unsupported light_type: {kind}")
        if not light_active[index]:
            continue
        weight = np.where(valid, visibility[..., index], 0).astype(dtype, copy=False)
        axis = light_xdir[:, index].reshape(pose)
        if kind == _DIRECTIONAL:
            toward = -axis
        else:
            toward, distance = _unit(light_xpos[:, index].reshape(pose) - position)
            if light_attenuation is not None:
                constant, linear, quadratic = light_attenuation[index]
                divisor = constant + distance * (linear + distance * quadratic)
                weight = np.divide(weight, divisor, out=np.zeros_like(weight), where=divisor > 0)
            if kind == _SPOT:
                cutoff = 45 if light_cutoff is None else light_cutoff[index]
                if cutoff != 180:
                    exponent = 10 if light_exponent is None else light_exponent[index]
                    cosine = -np.sum(toward * axis, axis=-1)
                    limit = 0 if cutoff == 90 else np.cos(np.deg2rad(cutoff))
                    weight *= np.where(cosine >= limit, np.clip(cosine, 0, 1) ** exponent, 0)

        lambert = np.maximum(np.sum(normal * toward, axis=-1), 0)
        half, half_length = _unit(eye + toward)
        cosine = np.clip(np.sum(normal * half, axis=-1), 0, 1)
        highlight = np.where((lambert > 0) & (eye_length > 0) & (half_length > 0), strength * cosine**power, 0)
        diffuse = albedo * light_diffuse[index] * lambert[..., None]
        specular = light_specular[index] * highlight[..., None]
        rgb += weight[..., None] * (diffuse + specular)
    return np.where(hit, rgb, 0), valid.copy()
