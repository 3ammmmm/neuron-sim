"""World-space diffuse lighting, independent of rasterization."""

import numpy as np

_SPOT, _DIRECTIONAL, _POINT = 0, 1, 2


def run(
    position: np.ndarray,
    normal: np.ndarray,
    valid: np.ndarray,
    material_diffuse: np.ndarray,
    *,
    light_xpos: np.ndarray,
    light_xdir: np.ndarray,
    light_type: np.ndarray,
    light_active: np.ndarray,
    light_diffuse: np.ndarray,
    light_attenuation: np.ndarray | None = None,
    light_cutoff: np.ndarray | None = None,
    light_exponent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unclipped per-light (E,...,L,3) and summed (E,...,3) diffuse RGB.

    Surface coordinates, unit normals and material RGB have shape (E,...,3),
    valid has shape (E,...). camlight poses are (E,L,3); light_xdir is the
    unit direction of propagation, opposite the direction toward the source.
    Model arrays have shape (L,) or (L,3), using mjtLightType codes. Point
    and spot lights use constant/linear/quadratic attenuation (default 1,0,0);
    spots default to a 45 degree cutoff and exponent 10. Coincident points
    and nonpositive attenuation denominators contribute zero.
    """
    per_light = np.zeros((*valid.shape, len(light_type), 3), dtype=position.dtype)
    pose_shape = (position.shape[0],) + (1,) * (position.ndim - 2) + (3,)
    for index, kind in enumerate(light_type):
        if kind not in (_DIRECTIONAL, _POINT, _SPOT):
            raise NotImplementedError(f"unsupported light_type: {kind}")
        if not light_active[index]:
            continue
        direction = light_xdir[:, index].reshape(pose_shape)
        weight = 1
        if kind == _DIRECTIONAL:
            toward = -direction
        else:
            delta = light_xpos[:, index].reshape(pose_shape) - position
            distance = np.linalg.norm(delta, axis=-1, keepdims=True)
            toward = np.divide(delta, distance, out=np.zeros_like(delta), where=distance > 0)
            if light_attenuation is not None:
                constant, linear, quadratic = light_attenuation[index]
                divisor = constant + distance * (linear + distance * quadratic)
                weight = np.divide(1, divisor, out=np.zeros_like(distance), where=divisor > 0)
            if kind == _SPOT:
                cutoff = 45 if light_cutoff is None else light_cutoff[index]
                exponent = 10 if light_exponent is None else light_exponent[index]
                if cutoff != 180:
                    cosine = -np.sum(direction * toward, axis=-1, keepdims=True)
                    limit = 0 if cutoff == 90 else np.cos(np.deg2rad(cutoff))
                    weight = weight * np.where(cosine >= limit, np.clip(cosine, 0, 1) ** exponent, 0)

        lambert = np.maximum(np.sum(normal * toward, axis=-1, keepdims=True), 0)
        rgb = material_diffuse * light_diffuse[index] * (lambert * weight)
        per_light[..., index, :] = np.where(valid[..., None], rgb, 0)
    return per_light, per_light.sum(axis=-2)
