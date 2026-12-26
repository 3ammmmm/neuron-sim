# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_util.h,
#   intern/cycles/kernel/sample/mapping.h, intern/cycles/kernel/sample/mis.h, intern/cycles/util/math_float3.h,
#   intern/cycles/kernel/geom/geom.h (ray offset).
# Changes: NumPy forms batched over rays with broadcasting; isotropic GGX only; a fixed-epsilon ray offset along the
#   geometric normal; the orthonormal basis of Duff et al. 2017; the visible-normal sampling of Heitz 2018.
"""Shared path-tracing formulas in NumPy: vectors, local frames, direction sampling, GGX, Fresnel, MIS and
normal maps (tangent frames and normal perturbation).

Vectors are arrays whose last axis has length 3; every function broadcasts over the leading axes. The result has
the floating dtype of the array arguments (float32 stays float32; plain Python numbers do not widen it; integer
arrays compute in float64). Zero inputs never raise or warn: every division uses a safe denominator.

Directions point away from the surface. Local frames have the normal on +z. Roughness callers turn a roughness r
into ``alpha = max(r * r, 0.01)`` before calling the GGX functions; here ``alpha`` is used as given.

These functions run on the host. The kernel role holds emitters of the same formulas for the device kernels.
"""

from math import pi

import numpy as np


def _floats(*values):
    """Cast the arguments to one floating dtype taken from the array arguments only."""
    kinds = [np.asarray(value).dtype for value in values if isinstance(value, (np.ndarray, np.generic))]
    dtype = np.result_type(*kinds) if kinds else np.dtype(np.float64)
    if not np.issubdtype(dtype, np.floating):
        dtype = np.dtype(np.float64)
    return dtype, tuple(np.asarray(value, dtype=dtype) for value in values)


def _stack(dtype, *parts):
    """Stack equal-role arrays on a new last axis, broadcasting them to one shape."""
    return np.stack(np.broadcast_arrays(*parts), axis=-1).astype(dtype, copy=False)


def _safe(mask, value):
    """``value`` where ``mask`` holds, else 1: a denominator that never divides by zero."""
    return np.where(mask, value, 1.0)


def luminance(rgb):
    """Relative luminance ``0.2126 r + 0.7152 g + 0.0722 b`` of linear RGB ``(..., 3)``; returns ``(...)``."""
    dtype, (rgb,) = _floats(rgb)
    value = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.asarray(value, dtype=dtype)


def dot(a, b):
    """Dot product over the last axis; returns ``(...)``."""
    dtype, (a, b) = _floats(a, b)
    value = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
    return np.asarray(value, dtype=dtype)


def normalize(v):
    """Unit vector along ``v``; a zero vector stays zero."""
    dtype, (v,) = _floats(v)
    length2 = dot(v, v)
    positive = length2 > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        scale = np.where(positive, 1.0 / np.sqrt(_safe(positive, length2)), 0.0)
    return (v * scale[..., None]).astype(dtype, copy=False)


def cross(a, b):
    """Cross product ``a x b`` over the last axis."""
    dtype, (a, b) = _floats(a, b)
    return _stack(dtype,
                  a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                  a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                  a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


def reflect(w, n):
    """Mirror direction ``2 dot(w, n) n - w`` of ``w`` (pointing away from the surface) about ``n``."""
    dtype, (w, n) = _floats(w, n)
    twice = 2.0 * dot(w, n)
    return (twice[..., None] * n - w).astype(dtype, copy=False)


def orthonormal_basis(n):
    """Tangent ``t`` and bitangent ``b`` with ``(t, b, n)`` right-handed and orthonormal for a unit ``n``.

    Branchless construction of Duff et al. 2017: ``s = 1 if n.z >= 0 else -1``, ``a = -1 / (s + n.z)``,
    ``c = n.x n.y a``, ``t = (1 + s n.x^2 a, s c, -s n.x)``, ``b = (c, s + n.y^2 a, -n.y)``. Returns ``(t, b)``.
    """
    dtype, (n,) = _floats(n)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    sign = np.where(z >= 0, 1.0, -1.0).astype(dtype, copy=False)
    a = -1.0 / (sign + z)
    c = x * y * a
    t = _stack(dtype, 1.0 + sign * (x * x * a), sign * c, -(sign * x))
    b = _stack(dtype, c, sign + y * y * a, -y)
    return t, b


def to_world(local, n):
    """World vector ``local.x t + local.y b + local.z n`` of a vector given in the frame of normal ``n``."""
    dtype, (local, n) = _floats(local, n)
    t, b = orthonormal_basis(n)
    value = local[..., 0:1] * t + local[..., 1:2] * b + local[..., 2:3] * n
    return value.astype(dtype, copy=False)


def to_local(v, n):
    """Components ``(dot(v, t), dot(v, b), dot(v, n))`` of ``v`` in the frame of normal ``n``."""
    dtype, (v, n) = _floats(v, n)
    t, b = orthonormal_basis(n)
    return _stack(dtype, dot(v, t), dot(v, b), dot(v, n))


def sincos_turn(u):
    """``(sin, cos)`` of the angle ``2 pi u - pi`` for uniforms ``u`` in [0, 1)."""
    dtype, (u,) = _floats(u)
    angle = (2.0 * pi) * u - pi
    return np.sin(angle).astype(dtype, copy=False), np.cos(angle).astype(dtype, copy=False)


def cosine_hemisphere(u1, u2):
    """Cosine-weighted direction about +z from two uniforms.

    ``r = sqrt(u1)``, ``(s, c) = sincos_turn(u2)``, direction ``(r c, r s, sqrt(max(0, 1 - u1)))``.
    Returns ``(direction (..., 3), pdf (...))`` with ``pdf = z / pi`` per steradian.
    """
    dtype, (u1, u2) = _floats(u1, u2)
    r = np.sqrt(np.maximum(u1, 0.0))
    s, c = sincos_turn(u2)
    z = np.sqrt(np.maximum(1.0 - u1, 0.0))
    direction = _stack(dtype, r * c, r * s, z)
    pdf = np.asarray(z * (1.0 / pi), dtype=dtype)
    return direction, pdf


def uniform_cone(u1, u2, cos_max):
    """Uniform direction about +z inside the cone ``z >= cos_max`` from two uniforms.

    ``z = 1 - u1 (1 - cos_max)``, ``r = sqrt(max(0, 1 - z^2))``, ``(s, c) = sincos_turn(u2)``; returns the local
    direction ``(r c, r s, z)``. Its pdf, ``1 / (2 pi (1 - cos_max))``, is left to the caller.
    """
    dtype, (u1, u2, cos_max) = _floats(u1, u2, cos_max)
    z = 1.0 - u1 * (1.0 - cos_max)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    s, c = sincos_turn(u2)
    return _stack(dtype, r * c, r * s, z)


def ggx_d(cos_h, alpha):
    """Isotropic GGX normal distribution ``alpha^2 / (pi (cos_h^2 (alpha^2 - 1) + 1)^2)``; 0 for ``cos_h <= 0``."""
    dtype, (cos_h, alpha) = _floats(cos_h, alpha)
    a2 = alpha * alpha
    base = (cos_h * cos_h) * (a2 - 1.0) + 1.0
    denominator = pi * (base * base)
    valid = (cos_h > 0) & (denominator > 0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value = np.where(valid, a2 / _safe(valid, denominator), 0.0)
    return np.asarray(value, dtype=dtype)


def ggx_lambda(cos, alpha):
    """Smith masking term ``(-1 + sqrt(1 + alpha^2 (1 - cos^2) / cos^2)) / 2``; infinite at ``cos = 0``."""
    dtype, (cos, alpha) = _floats(cos, alpha)
    c2 = cos * cos
    positive = c2 > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tan2 = (1.0 - c2) / _safe(positive, c2)
        root = np.sqrt(np.maximum(1.0 + (alpha * alpha) * tan2, 0.0))
        value = np.where(positive, (root - 1.0) * 0.5, np.inf)
    return np.asarray(value, dtype=dtype)


def ggx_g1(cos, alpha):
    """Smith masking ``1 / (1 + lambda(cos))``; 0 at ``cos = 0``."""
    dtype, (cos, alpha) = _floats(cos, alpha)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value = 1.0 / (1.0 + ggx_lambda(cos, alpha))
    return np.asarray(value, dtype=dtype)


def ggx_g2(cos_o, cos_i, alpha):
    """Height-correlated Smith masking-shadowing ``1 / (1 + lambda(cos_o) + lambda(cos_i))``."""
    dtype, (cos_o, cos_i, alpha) = _floats(cos_o, cos_i, alpha)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value = 1.0 / (1.0 + ggx_lambda(cos_o, alpha) + ggx_lambda(cos_i, alpha))
    return np.asarray(value, dtype=dtype)


def ggx_sample_visible(wo_local, alpha, u1, u2):
    """Half vector sampled from the GGX distribution of normals visible from ``wo_local`` (Heitz 2018).

    ``wo_local`` is the outgoing direction in the local frame (+z normal). Returns the unit half vector
    ``(..., 3)`` in the local frame, on the upper hemisphere. Its reflection pdf is
    ``ggx_g1(cos_o) ggx_d(h.z) / (4 cos_o)``.
    """
    dtype, (wo, alpha, u1, u2) = _floats(wo_local, alpha, u1, u2)
    v = normalize(_stack(dtype, alpha * wo[..., 0], alpha * wo[..., 1], wo[..., 2]))
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    l2 = vx * vx + vy * vy
    positive = l2 > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        inverse = 1.0 / np.sqrt(_safe(positive, l2))
    t1 = _stack(dtype, np.where(positive, -vy * inverse, 1.0), np.where(positive, vx * inverse, 0.0),
                np.zeros_like(vx))
    t2 = cross(v, t1)
    r = np.sqrt(np.maximum(u1, 0.0))
    s, c = sincos_turn(u2)
    p1 = r * c
    p2 = r * s
    w = 0.5 * (1.0 + vz)
    p2 = (1.0 - w) * np.sqrt(np.maximum(1.0 - p1 * p1, 0.0)) + w * p2
    pz = np.sqrt(np.maximum(1.0 - p1 * p1 - p2 * p2, 0.0))
    normal = p1[..., None] * t1 + p2[..., None] * t2 + pz[..., None] * v
    h = _stack(dtype, alpha * normal[..., 0], alpha * normal[..., 1], np.maximum(normal[..., 2], 0.0))
    return normalize(h)


def schlick(f0, c):
    """Schlick Fresnel ``f0 + (1 - f0) (1 - c)^5``.

    ``f0`` is a scalar field or an RGB field: when it has one more axis than ``c``, its last axis is colour and
    ``c`` is broadcast over it.
    """
    dtype, (f0, c) = _floats(f0, c)
    if f0.ndim == c.ndim + 1:
        c = c[..., None]
    m = 1.0 - c
    m2 = m * m
    m5 = (m2 * m2) * m
    return np.asarray(f0 + (1.0 - f0) * m5, dtype=dtype)


def fresnel_dielectric(cos_i, eta):
    """Unpolarised dielectric Fresnel reflectance and the cosine of the refracted direction.

    ``cos_i >= 0`` is the cosine on the incident side and ``eta`` the incident index over the transmitted index.
    ``s2 = eta^2 (1 - cos_i^2)``; total internal reflection (``s2 >= 1``) returns ``(1, 0)``; otherwise
    ``cos_t = sqrt(1 - s2)``, ``rs = (eta cos_i - cos_t) / (eta cos_i + cos_t)``,
    ``rp = (cos_i - eta cos_t) / (cos_i + eta cos_t)`` and ``F = (rs^2 + rp^2) / 2``. Returns ``(F, cos_t)``.
    """
    dtype, (cos_i, eta) = _floats(cos_i, eta)
    s2 = (eta * eta) * (1.0 - cos_i * cos_i)
    total = s2 >= 1.0
    cos_t = np.sqrt(np.maximum(1.0 - s2, 0.0))
    ec, et = eta * cos_i, eta * cos_t
    den_s, den_p = ec + cos_t, cos_i + et
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        rs = (ec - cos_t) / _safe(den_s != 0, den_s)
        rp = (cos_i - et) / _safe(den_p != 0, den_p)
    reflectance = np.where(total, 1.0, 0.5 * (rs * rs + rp * rp))
    cos_t = np.where(total, 0.0, cos_t)
    return np.asarray(reflectance, dtype=dtype), np.asarray(cos_t, dtype=dtype)


def refract(w, n, eta, cos_t):
    """Refracted direction ``-eta w + (eta dot(w, n) - cos_t) n``.

    ``w`` points away from the surface on the side of ``n``; ``eta`` and ``cos_t`` are as returned by
    ``fresnel_dielectric``. The result points into the other side.
    """
    dtype, (w, n, eta, cos_t) = _floats(w, n, eta, cos_t)
    k = eta * dot(w, n) - cos_t
    return (k[..., None] * n - eta[..., None] * w).astype(dtype, copy=False)


def power_heuristic(a, b):
    """Multiple importance sampling weight ``a^2 / (a^2 + b^2)`` of the strategy with pdf ``a``; 0 when both are 0."""
    dtype, (a, b) = _floats(a, b)
    a2 = a * a
    total = a2 + b * b
    positive = total > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value = np.where(positive, a2 / _safe(positive, total), 0.0)
    return np.asarray(value, dtype=dtype)


def offset_origin(p, n, w, eps):
    """Ray origin ``p + n eps sign(dot(n, w))`` moved off the surface to the side ``w`` leaves; sign(0) = +1."""
    dtype, (p, n, w, eps) = _floats(p, n, w, eps)
    sign = np.where(dot(n, w) >= 0, 1.0, -1.0).astype(dtype, copy=False)
    step = eps * sign
    return (p + n * step[..., None]).astype(dtype, copy=False)


# A tangent whose part perpendicular to the normal has a squared length at most this counts as zero.
_TANGENT_TINY = 1e-12


def tangent_frame(n, t):
    """Tangent frame ``(t', b)`` of a unit normal ``n`` and a tangent ``t`` (Gram-Schmidt).

    ``t' = normalize(t - dot(t, n) n)`` and ``b = cross(n, t')``, so ``(t', b, n)`` is right-handed and
    orthonormal. Where the part of ``t`` perpendicular to ``n`` has a squared length of at most 1e-12 (a zero
    tangent, or one parallel to the normal) both ``t'`` and ``b`` are zero.
    """
    dtype, (n, t) = _floats(n, t)
    along = dot(t, n)
    perpendicular = t - along[..., None] * n
    length2 = dot(perpendicular, perpendicular)
    usable = length2 > _TANGENT_TINY
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        scale = np.where(usable, 1.0 / np.sqrt(_safe(usable, length2)), 0.0)
    tangent = (perpendicular * scale[..., None]).astype(dtype, copy=False)
    return tangent, cross(n, tangent)


def perturb_normal(n, t, local):
    """The normal ``normalize(local.x t' + local.y b + local.z n)`` of a tangent-space vector ``local``.

    ``(t', b)`` is ``tangent_frame(n, t)``. ``n`` is returned unchanged where the tangent frame is zero or the
    combined vector is zero, so a zero tangent never moves the normal.
    """
    dtype, (n, t, local) = _floats(n, t, local)
    tangent, bitangent = tangent_frame(n, t)
    combined = local[..., 0:1] * tangent + local[..., 1:2] * bitangent + local[..., 2:3] * n
    mapped = normalize(combined)
    usable = (dot(tangent, tangent) > 0) & (dot(mapped, mapped) > 0)
    return np.where(usable[..., None], mapped, n).astype(dtype, copy=False)
