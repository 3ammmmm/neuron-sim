"""Specular environment lighting from a shared prefiltered cubemap."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.lighting.point_shadow.reference import _address
from neuron_sim.render.lighting.reflection_probe.reference import _unit
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip


class EnvSpecular(NamedTuple):
    reflected: np.ndarray
    lod: np.ndarray
    specular: np.ndarray
    diffuse_weight: np.ndarray
    sampled: np.ndarray


def render_env_specular(normal, view, roughness, metallic, base_rgb, valid, levels):
    """Return world reflection, continuous LOD, linear specular RGB, RGB diffuse weight and sample mask.

    Scalars have shape (E,...), vectors append 3. View points to the eye.
    Shared levels are finest first, each (6,N,N,3) in point_shadow order,
    linear float or uint8 / 255. Filter within faces, clamping at edges.
    Roughness, metallic and base reflectance are clamped to [0,1]. Schlick
    uses clamped N.V and F0 from .04 (dielectric) to base_rgb (metal).
    Multiply the diffuse term by (1-F)*(1-metallic), even without a map.
    None, empty levels or nonfinite samples give black specular and False.
    Invalid surfaces, zero directions or nonfinite inputs zero all outputs.
    """
    shape, dtype = valid.shape, normal.dtype
    vectors = normal, view, base_rgb
    if not shape or any(field.shape != (*shape, 3) for field in vectors):
        raise ValueError('expected (E,...) mask and matching RGB and world vectors')
    if roughness.shape != shape or metallic.shape != shape:
        raise ValueError('expected per-pixel roughness and metallic')
    if valid.dtype != np.bool_ or dtype not in (np.float32, np.float64):
        raise TypeError('expected boolean mask and float32 or float64 normal')
    if any(field.dtype != dtype for field in (view, base_rgb, roughness, metallic)):
        raise TypeError('expected shared floating precision')
    if levels is None:
        levels = ()
    for cube in levels:
        if cube.ndim != 4 or cube.shape != (6, cube.shape[1], cube.shape[1], 3) or not cube.size:
            raise ValueError('expected nonempty (6,N,N,3) cubemap levels')

    surface, normal_ok = _unit(normal)
    eye, view_ok = _unit(view)
    active = valid & normal_ok & view_ok & np.isfinite(roughness) & np.isfinite(metallic)
    active &= np.isfinite(base_rgb).all(axis=-1)
    cosine = np.sum(surface * eye, axis=-1, keepdims=True)
    reflected = np.where(active[..., None], 2 * cosine * surface - eye, 0)
    lod = np.where(active, np.clip(roughness, 0, 1), 0) * max(len(levels) - 1, 0)
    face, uv, _ = _address(reflected)
    sizes = tuple(cube.shape[1:3] for cube in levels)
    textures = tuple(zip(*levels, strict=True))
    with np.errstate(invalid='ignore', over='ignore'):
        light, sampled = sample_texture_mip((sizes,) * len(textures), textures, face, uv, lod, active)
    sampled &= np.isfinite(light).all(axis=-1)

    metal = np.clip(np.where(active, metallic, 0), 0, 1)[..., None]
    base = np.clip(np.where(active[..., None], base_rgb, 0), 0, 1)
    f0 = 0.04 * (1 - metal) + base * metal
    fresnel = f0 + (1 - f0) * (1 - np.clip(cosine, 0, 1)) ** 5
    specular = np.where(sampled[..., None], light, 0) * fresnel
    diffuse = np.where(active[..., None], (1 - fresnel) * (1 - metal), 0)
    return EnvSpecular(reflected, lod, specular, diffuse, sampled)
