"""Batched shading of thin surfaces with independent front and back materials."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.material_lighting.reference import material_lighting
from neuron_sim.render.texture.normal_texture_frame.reference import _unit


class MaterialSide(NamedTuple):
    base_rgb: np.ndarray
    transmission_rgb: np.ndarray
    mat_specular: np.ndarray
    mat_shininess: np.ndarray
    normal_rgb: np.ndarray
    sampled: np.ndarray


class TwoSidedMaterial(NamedTuple):
    rgb: np.ndarray
    reflected: np.ndarray
    transmitted: np.ndarray
    tangent: np.ndarray
    bitangent: np.ndarray
    world_normal: np.ndarray
    applied: np.ndarray
    back_facing: np.ndarray
    valid: np.ndarray


def two_sided_material(position, normal, tangent, handedness, view, valid, two_sided,
                       front, back, visibility, *, ambient, **lights):
    """Shade visible samples (E,...), with vectors and colors appending 3.

    The winding normal faces front at dot(normal, surface-to-eye) >= 0.
    Missing/zero directions are misses. two_sided is scalar or per sample.
    Keep the U tangent and mesh handedness (+/-1), flipping N and B together.
    An unusable frame or absent/invalid map gives the oriented geometric N
    and zero tangent axes. sampled refers only to the normal texture.

    Both RGB coefficients are pre-textured, per side. Use material_lighting
    light arguments and visibility for both lobes. Only two-sided surfaces
    transmit opposite-hemisphere diffuse light, without ambient or gloss.
    Return unclipped linear colors; misses and culled samples are zero.
    """
    shape = valid.shape
    two_sided = np.asarray(two_sided)
    if not shape or two_sided.shape not in ((), shape) or handedness.shape != shape:
        raise ValueError("expected surface masks and handedness for (E,...)")
    if valid.dtype != np.bool_ or two_sided.dtype != np.bool_:
        raise TypeError("expected boolean validity and two_sided")
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or handedness.dtype != dtype:
        raise TypeError("expected shared float32 or float64 precision")
    for side in (front, back):
        vectors = (position, normal, tangent, view, side.base_rgb, side.transmission_rgb, side.normal_rgb)
        scalars = (side.mat_specular, side.mat_shininess)
        if any(field.shape != shape + (3,) for field in vectors):
            raise ValueError("expected vectors and RGB triples per surface")
        if any(field.shape != shape for field in (*scalars, side.sampled)):
            raise ValueError("expected scalar material fields per surface")
        if side.sampled.dtype != np.bool_ or any(field.dtype != dtype for field in (*vectors, *scalars)):
            raise TypeError("expected matching floating precision and boolean sample bits")

    usable = valid & np.isfinite(normal).all(-1) & np.isfinite(view).all(-1)
    usable &= normal.any(-1) & view.any(-1)
    axis = _unit(np.where(usable[..., None], normal, 0))
    eye = _unit(np.where(usable[..., None], view, 0))
    reverse = np.sum(axis * eye, axis=-1) < 0
    hit = usable & (~reverse | two_sided)
    reverse &= hit
    axis = np.where(hit[..., None], np.where(reverse[..., None], -axis, axis), 0)
    side = MaterialSide(*(np.where(reverse[..., None] if first.ndim > valid.ndim else reverse, second, first)
                          for first, second in zip(front, back, strict=True)))

    active = hit & side.sampled & np.isfinite(side.normal_rgb).all(-1)
    active &= np.isfinite(tangent).all(-1) & (np.abs(handedness) == 1)
    source = _unit(np.where(active[..., None], tangent, 0))
    perpendicular = np.cross(axis, source)
    local = 2 * np.where(active[..., None], side.normal_rgb, 0.5) - 1
    applied = active & local.any(-1) & (np.linalg.norm(perpendicular, axis=-1) > np.finfo(dtype).eps)
    perpendicular = _unit(np.where(applied[..., None], perpendicular, 0))
    along_u = _unit(np.cross(perpendicular, axis))
    along_v = perpendicular * np.where(applied, handedness, 0)[..., None]
    mapped = along_u * local[..., :1] + along_v * local[..., 1:2] + axis * local[..., 2:]
    world = np.where(applied[..., None], _unit(mapped), axis)

    missing = np.zeros_like(hit)
    zero = np.zeros_like(handedness)
    reflected, _ = material_lighting(
        position, world, eye, hit, side.base_rgb, side.mat_specular, side.mat_shininess,
        side.base_rgb, missing, visibility, ambient=ambient, **lights,
    )
    transmitted, _ = material_lighting(
        position, -world, eye, hit & two_sided, side.transmission_rgb, zero, zero,
        side.transmission_rgb, missing, visibility, ambient=np.zeros_like(ambient), **lights,
    )
    return TwoSidedMaterial(reflected + transmitted, reflected, transmitted, along_u, along_v,
                            world, applied, reverse, hit)
