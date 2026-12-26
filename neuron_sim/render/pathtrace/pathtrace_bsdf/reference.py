# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/closure/bsdf_diffuse.h, intern/cycles/kernel/closure/bsdf_microfacet.h,
#   intern/cycles/kernel/closure/bsdf_principled_diffuse.h, intern/cycles/kernel/closure/bsdf.h.
# Changes: NumPy forms batched over rays; a reduced principled surface (Lambert diffuse, isotropic GGX reflection
#   with visible-normal sampling and height-correlated masking, smooth dielectric glass, isotropic GGX rough
#   dielectric glass) mixed by fixed lobe weights and sampled with one-sample MIS over the lobes; two-sided
#   reflection; no radiance scaling by eta^2.
# Note on the dielectric specular layer: its Fresnel term is the exact dielectric Fresnel of the index whose
#   normal reflectance is f0 = 0.08 specular (zero when specular is 0), not Schlick(f0). Schlick reflects at
#   grazing angles even for f0 = 0, so a white diffuse surface with specular 0 would return more energy than it
#   receives; with the exact form it is a pure Lambert surface and its sample weight is 1.
# Note on the diffuse lobe: it is weighted by 1 - F_s(cos_o), the light the specular layer lets through at the
#   outgoing angle, in place of the directional albedo tables of the upstream principled surface. A constant
#   1 - f0 weight let the total albedo of a white surface rise above 1 at grazing angles, where F_s goes to 1.
# Note on rough glass: the microfacet dielectric of bsdf_microfacet.h (GGX, visible-normal sampling, the
#   generalised half vector of refraction), reduced to the exact dielectric Fresnel of the sampled microfacet and
#   the height-correlated masking term. Reflection or refraction is chosen by the lobe uniform rescaled inside the
#   glass interval, so the visible normal keeps both direction uniforms. Without eta^2 radiance scaling the
#   transmission term is the adjoint form (it carries the square of the index on the side of wi); a sample weight
#   is G2 / G1 times the lobe weight, at most 1 for a white glass.
"""Surface scattering of the path tracer in NumPy: evaluate and sample a reduced principled surface.

The surface mixes three lobes with fixed weights taken from the material row (``MATERIAL`` order of
``pathtrace_scene``: red, green, blue, metallic, roughness, specular, transmission, ior,
transmission_roughness):

- ``k_m = metallic``, ``k_t = (1 - metallic) transmission``, ``k_d = (1 - metallic)(1 - transmission)``.
- Diffuse: Lambert under the specular layer, ``f_d = k_d (1 - F_s(cos_o)) base / pi`` with ``F_s`` below. The
  layer reflects ``F_s(cos_o)`` at the outgoing angle and passes the rest to the diffuse base, so the total
  albedo of a white surface stays at or below 1 at every angle. This weight depends on ``wo`` only, so the diffuse
  lobe is not reciprocal when ``specular > 0``.
- Glossy: isotropic GGX reflection with ``alpha = max(roughness^2, ALPHA_MIN)``,
  ``f_s = C(h) D(h) G2 / (4 cos_o cos_i)``; the colour ``C = k_m schlick(base, wo.h) + k_d F_s(wo.h)`` is a
  metal (base colour Fresnel) plus the dielectric specular layer ``F_s``, the dielectric Fresnel of the index with
  normal reflectance ``f0 = 0.08 specular`` (``F_s = 0`` for ``f0 = 0``). Sampled from the visible normals,
  ``wi = reflect(wo, h)``.
- Glass with ``transmission_roughness = 0``: a smooth dielectric of index ``ior`` with the outside. Fresnel
  reflection or refraction is chosen by u1, the weight is ``k_t base / P_t``, a delta lobe (pdf 0).
- Glass with ``transmission_roughness = r > 0``: a rough dielectric (GGX, Walter et al. 2007) with
  ``alpha_t = max(r^2, ALPHA_MIN)``. The microfacet normal ``h`` is drawn from the visible normals with u1 and u2;
  the glass draw rescaled to [0, 1), ``(u0 - P_d - P_s) / P_t``, reflects when it is below
  ``F = fresnel_dielectric(wo.h, eta)`` and refracts through ``h`` otherwise. With ``eta`` the index on the side
  of ``wo`` over the index on the other side, ``evaluate`` gives ``k_t base F D G2 / (4 cos_o)`` when ``wi`` is on
  the side of ``wo`` (``h = normalize(wo + wi)``) and ``k_t base (1 - F) D G2 |wi.h| wo.h / ((eta wo.h +
  wi.h)^2 cos_o)`` when it is on the other side (``h`` the normalised ``eta wo + wi`` turned to the side of
  ``wo``). The pdf is ``P_t F D_v(h) / (4 wo.h)`` and ``P_t (1 - F) D_v(h) |wi.h| / (eta wo.h + wi.h)^2`` with
  the visible-normal density ``D_v(h) = G1(cos_o) D(h) wo.h / cos_o``. It is not a delta lobe.

Reflection is two-sided: the lobes use the shading normal flipped to the side of ``wo``. Glass refracts into
the material when ``wo`` is on the side of the outward normal (``eta = 1 / ior``) and out of it otherwise
(``eta = ior``). Lobes are picked by u0 with probabilities proportional to
``P_d = k_d (1 - F_s(cos_o)) lum(base)``, ``P_s = lum(k_m schlick(base, cos_o) + k_d F_s(cos_o))`` and
``P_t = k_t lum(base)``; a sampled non-delta direction is weighted by ``value / pdf`` of ``evaluate`` (one-sample
MIS over the non-delta lobes, rough glass included). A non-delta sample that lands on the wrong side of the
surface (a reflection below it, a refraction above it) is dropped: its weight and pdf are zero. Only the rough
glass lobe gives ``evaluate`` values for a ``wi`` on the other side of the surface from ``wo``.

A lane whose lobes are all zero (a black surface) or whose ``wo`` lies in the surface plane scatters nothing:
every output is zero there. Invalid lanes are zero as well. These functions run on the host (device
"reference"); the kernel role computes the same on the "simulator" and "trainium" devices.
"""

from math import pi

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_bsdf.static import ALPHA_MIN, BsdfSample, BsdfValue
from neuron_sim.render.pathtrace.pathtrace_math.reference import (
    cosine_hemisphere, dot, fresnel_dielectric, ggx_d, ggx_g1, ggx_g2, ggx_sample_visible, luminance, normalize,
    reflect, refract, schlick, to_local, to_world)
from neuron_sim.render.pathtrace.pathtrace_scene.static import MATERIAL

_SPECULAR = 0.08
_WIDTHS = {'material': len(MATERIAL), 'normal': 3, 'wo': 3, 'wi': 3, 'u': 4}
_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
# Column of the glass roughness in a material row.
_TRANSMISSION_ROUGHNESS = MATERIAL.index('transmission_roughness')


def _inputs(material, normal, wo, last, valid, name):
    """Check the arguments of ``evaluate`` (``name='wi'``) or ``sample`` (``name='u'``).

    Returns ``(material, normal, wo, last, valid)`` with the four arrays in one floating dtype (float32 or
    float64, the result type of the inputs). Raises TypeError for a non-boolean mask or non-float arrays and
    ValueError for wrong shapes (a material row has ``len(MATERIAL)`` columns).
    """
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace_bsdf: valid must be boolean, got {valid.dtype}')
    if valid.ndim != 2:
        raise ValueError(f'pathtrace_bsdf: valid must have shape (nenv, nray), got {valid.shape}')
    arrays = []
    for label, value in (('material', material), ('normal', normal), ('wo', wo), (name, last)):
        array = np.asarray(value)
        shape = (*valid.shape, _WIDTHS[label])
        if array.shape != shape:
            raise ValueError(f'pathtrace_bsdf: {label} must have shape {shape}, got {array.shape}')
        if array.dtype not in _FLOATS:
            raise TypeError(f'pathtrace_bsdf: {label} must be float32 or float64, got {array.dtype}')
        arrays.append(array)
    dtype = np.result_type(*arrays)
    return (*(array.astype(dtype, copy=False) for array in arrays), valid)


def _safe(mask, value):
    """``value`` where ``mask`` holds, else 1: a denominator that is never zero."""
    return np.where(mask, value, np.ones_like(value))


def _dielectric(cos, eta, f0):
    """Fresnel reflectance of the dielectric specular layer: exact dielectric Fresnel, 0 where ``f0`` is 0."""
    reflectance, _ = fresnel_dielectric(cos, eta)
    return np.where(f0 > 0, reflectance, np.zeros_like(reflectance))


class _Lobes:
    """Per-lane lobe weights, frame and selection probabilities shared by ``evaluate`` and ``sample``."""

    def __init__(self, material, normal, wo, valid):
        self.base = material[..., :3]
        metallic, roughness, specular, transmission, ior = (material[..., column] for column in range(3, 8))
        glass_roughness = material[..., _TRANSMISSION_ROUGHNESS]
        cos_no = dot(normal, wo)
        self.front = cos_no >= 0
        self.normal = np.where(self.front[..., None], normal, -normal)
        self.cos_o = np.abs(cos_no)
        self.k_m = metallic
        self.k_t = (1 - metallic) * transmission
        self.k_d = (1 - metallic) * (1 - transmission)
        self.f0 = _SPECULAR * specular
        root = np.sqrt(np.maximum(self.f0, 0))
        self.eta_s = (1 - root) / (1 + root)
        self.alpha = np.maximum(roughness * roughness, ALPHA_MIN)
        self.ior = _safe(ior > 0, ior)
        self.eta = np.where(self.front, 1 / self.ior, self.ior)
        self.rough = glass_roughness > 0
        self.alpha_t = np.maximum(glass_roughness * glass_roughness, ALPHA_MIN)
        lum = luminance(self.base)
        reflected = _dielectric(self.cos_o, self.eta_s, self.f0)
        self.k_diffuse = self.k_d * (1 - reflected)
        p_diffuse = self.k_diffuse * lum
        layer = self.k_d * reflected
        p_glossy = luminance(self.k_m[..., None] * schlick(self.base, self.cos_o) + layer[..., None])
        p_glass = self.k_t * lum
        total = p_diffuse + p_glossy + p_glass
        self.usable = valid & (total > 0) & (self.cos_o > 0)
        total = _safe(self.usable, total)
        zero = np.zeros_like(total)
        self.p_diffuse = np.where(self.usable, p_diffuse / total, zero)
        self.p_glossy = np.where(self.usable, p_glossy / total, zero)
        self.p_glass = np.where(self.usable, p_glass / total, zero)


def _reflection(lobes, wo, wi):
    """``(value, pdf)`` of the diffuse and glossy lobes for ``wi``; zero unless ``wi`` is on the side of ``wo``."""
    normal = lobes.normal
    cos_i = dot(normal, wi)
    above = lobes.usable & (cos_i > 0)
    cos_o = _safe(lobes.usable, lobes.cos_o)
    cos_i = _safe(above, cos_i)
    half = normalize(wo + wi)
    cos_h = dot(normal, half)
    cos_oh = dot(wo, half)
    distribution = ggx_d(cos_h, lobes.alpha)
    quarter = 1 / (4 * cos_o)
    glossy = distribution * ggx_g2(cos_o, cos_i, lobes.alpha) * quarter
    layer = lobes.k_d * _dielectric(cos_oh, lobes.eta_s, lobes.f0)
    colour = lobes.k_m[..., None] * schlick(lobes.base, cos_oh) + layer[..., None]
    lambert = (lobes.k_diffuse * (1 / pi) * cos_i)[..., None] * lobes.base
    value = colour * glossy[..., None] + lambert
    pdf = (lobes.p_diffuse * (cos_i * (1 / pi))
           + lobes.p_glossy * ggx_g1(cos_o, lobes.alpha) * distribution * quarter)
    value = np.where(above[..., None], value, np.zeros_like(value))
    pdf = np.where(above, pdf, np.zeros_like(pdf))
    return value, pdf


def _rough_glass(lobes, wo, wi):
    """``(value, pdf)`` of the rough glass lobe for ``wi`` on either side; zero on lanes without rough glass.

    ``h`` is ``normalize(wo + wi)`` when ``wi`` is on the side of ``wo`` and the normalised ``eta wo + wi`` when it
    is on the other side, turned to the side of ``wo``. A pair is used only when ``wo.h > 0`` and ``wi.h`` has the
    sign of ``cos_i`` (both directions see the microfacet from their own side).
    """
    normal, eta = lobes.normal, lobes.eta
    cos_i = dot(normal, wi)
    below = cos_i < 0
    half = normalize(np.where(below[..., None], eta[..., None] * wo + wi, wo + wi))
    cos_h = dot(normal, half)
    flip = cos_h < 0
    half = np.where(flip[..., None], -half, half)
    cos_h = np.abs(cos_h)
    cos_oh = dot(wo, half)
    cos_ih = dot(wi, half)
    fresnel, _ = fresnel_dielectric(np.maximum(cos_oh, 0), eta)
    denominator = eta * cos_oh + cos_ih
    squared = denominator * denominator
    side = np.where(below, (cos_ih < 0) & (squared > 0), cos_i > 0)
    active = lobes.usable & lobes.rough & (cos_oh > 0) & side
    cos_o = _safe(lobes.usable, lobes.cos_o)
    through = (1 - fresnel) * cos_oh * -cos_ih / _safe(active, squared)
    scale = np.where(below, through, 0.25 * fresnel) / cos_o
    distribution = ggx_d(cos_h, lobes.alpha_t) * scale
    masking = ggx_g2(cos_o, _safe(active, np.abs(cos_i)), lobes.alpha_t)
    value = (lobes.k_t * masking * distribution)[..., None] * lobes.base
    pdf = lobes.p_glass * ggx_g1(cos_o, lobes.alpha_t) * distribution
    value = np.where(active[..., None], value, np.zeros_like(value))
    pdf = np.where(active, pdf, np.zeros_like(pdf))
    return value, pdf


def _evaluate(lobes, wo, wi):
    """``(value, pdf)`` of every non-delta lobe for ``wi``.

    Lanes without rough glass keep the diffuse and glossy result unchanged (zero for ``wi`` on the other side);
    on lanes with rough glass its value and pdf are added.
    """
    value, pdf = _reflection(lobes, wo, wi)
    glass_value, glass_pdf = _rough_glass(lobes, wo, wi)
    value = np.where(lobes.rough[..., None], value + glass_value, value)
    pdf = np.where(lobes.rough, pdf + glass_pdf, pdf)
    return value, pdf


def _rough_direction(lobes, wo, wo_local, choice, first, second):
    """Rough glass direction and its refraction flag, from the visible normal (u1, u2) and the glass draw (u0).

    The glass draw ``(u0 - P_d - P_s) / P_t`` reflects below ``F(wo.h)`` and refracts through ``h`` otherwise
    (never under total internal reflection, where ``F = 1``).
    """
    shading = lobes.normal
    half = to_world(ggx_sample_visible(wo_local, lobes.alpha_t, first, second), shading)
    cos_oh = np.maximum(dot(wo, half), 0)
    fresnel, cos_t = fresnel_dielectric(cos_oh, lobes.eta)
    draw = (choice - (lobes.p_diffuse + lobes.p_glossy)) / _safe(lobes.p_glass > 0, lobes.p_glass)
    refracts = (draw >= fresnel) & (fresnel < 1)
    wi = np.where(refracts[..., None], refract(wo, half, lobes.eta, cos_t), reflect(wo, half))
    return wi, refracts


def evaluate(material, normal, wo, wi, valid):
    """Return ``BsdfValue(value, pdf)`` of the surface for the directions ``wo`` and ``wi``.

    ``material (nenv, nray, 9)`` material rows in ``MATERIAL`` order (texture already in the base colour),
    ``normal (nenv, nray, 3)`` unit outward shading normals, ``wo (nenv, nray, 3)`` unit directions toward the
    previous vertex, ``wi (nenv, nray, 3)`` unit directions toward the light or next vertex, ``valid (nenv, nray)``
    booleans.

    ``value (nenv, nray, 3)`` is ``f |cos_i|`` of the diffuse, glossy and rough glass lobes (smooth glass is a delta
    and adds nothing here) and ``pdf (nenv, nray)`` the solid-angle density with which ``sample`` produces ``wi``.
    Both are zero when ``wi`` is not on the side of ``wo`` (except through rough glass), on black surfaces, when
    ``wo`` is in the surface plane and on invalid lanes. float32 and float64 inputs are accepted; the result has
    their dtype. Raises TypeError for a non-boolean mask or non-float arrays and ValueError for wrong shapes.
    """
    material, normal, wo, wi, valid = _inputs(material, normal, wo, wi, valid, 'wi')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value, pdf = _evaluate(_Lobes(material, normal, wo, valid), wo, wi)
    return BsdfValue(value, pdf)


def sample(material, normal, wo, u, valid):
    """Return ``BsdfSample(wi, weight, pdf, delta, transmit)``: one scattered direction per ray.

    ``material``, ``normal``, ``wo`` and ``valid`` as in ``evaluate``; ``u (nenv, nray, 4)`` the four
    ``BLOCK_BSDF`` uniforms in [0, 1). u0 picks the lobe (cumulative: diffuse, glossy, glass); u1 and u2 place
    the direction (cosine-weighted for diffuse, GGX visible normals for glossy and rough glass). On smooth glass,
    reflection is taken when ``u1`` is below the Fresnel reflectance, else refraction; on rough glass, when u0
    rescaled inside the glass interval is below the Fresnel reflectance of the sampled microfacet. u3 is not used.

    For the diffuse, glossy and rough glass lobes ``weight = value / pdf`` of ``evaluate`` at the sampled ``wi``
    and ``pdf`` is that density (both zero when the sampled ``wi`` falls on the wrong side of the surface). For
    smooth glass ``weight = k_t base / P_t``, ``pdf = 0`` and ``delta`` True. ``transmit`` is True when ``wi``
    passed through the surface (refraction on either glass). Black surfaces, ``wo`` in the surface plane and
    invalid lanes give zeros. float32 and float64 inputs are accepted; the result has their dtype. Raises
    TypeError for a non-boolean mask or non-float arrays and ValueError for wrong shapes.
    """
    material, normal, wo, u, valid = _inputs(material, normal, wo, u, valid, 'u')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lobes = _Lobes(material, normal, wo, valid)
        shading = lobes.normal
        choice, first, second = u[..., 0], u[..., 1], u[..., 2]

        local, _ = cosine_hemisphere(first, second)
        diffuse_wi = to_world(local, shading)
        wo_local = to_local(wo, shading)
        half = to_world(ggx_sample_visible(wo_local, lobes.alpha, first, second), shading)
        glossy_wi = reflect(wo, half)

        fresnel, cos_t = fresnel_dielectric(lobes.cos_o, lobes.eta)
        mirror = first < fresnel
        glass_wi = np.where(mirror[..., None], reflect(wo, shading), refract(wo, shading, lobes.eta, cos_t))
        glass_weight = (lobes.k_t / _safe(lobes.p_glass > 0, lobes.p_glass))[..., None] * lobes.base

        diffuse = choice < lobes.p_diffuse
        glass = ~diffuse & (lobes.p_glass > 0) & (choice >= lobes.p_diffuse + lobes.p_glossy)
        rough = glass & lobes.rough
        rough_wi, refracts = _rough_direction(lobes, wo, wo_local, choice, first, second)
        through = rough & refracts
        other_wi = np.where(diffuse[..., None], diffuse_wi, np.where(rough[..., None], rough_wi, glossy_wi))
        value, pdf = _evaluate(lobes, wo, other_wi)
        cos_i = dot(shading, other_wi)
        positive = (pdf > 0) & np.where(through, cos_i < 0, cos_i > 0)
        other_weight = np.where(positive[..., None], value / _safe(positive, pdf)[..., None], np.zeros_like(value))

    usable = lobes.usable
    delta = glass & ~lobes.rough & usable
    keep = usable[..., None]
    wi = np.where(keep, np.where(delta[..., None], glass_wi, other_wi), np.zeros_like(other_wi))
    weight = np.where(keep, np.where(delta[..., None], glass_weight, other_weight), np.zeros_like(other_weight))
    pdf = np.where(usable & ~delta & positive, pdf, np.zeros_like(pdf))
    transmit = (delta & ~mirror) | (through & positive & usable)
    return BsdfSample(wi, weight, pdf, delta, transmit)
