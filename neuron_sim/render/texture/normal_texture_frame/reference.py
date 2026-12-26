"""Batched tangent-space normal mapping on world-space triangles."""

from typing import NamedTuple

import numpy as np


class NormalTextureFrame(NamedTuple):
    tangent: np.ndarray
    bitangent: np.ndarray
    world_normal: np.ndarray
    applied: np.ndarray


def _scaled(value, axis):
    scale = np.max(np.abs(value), axis=axis, keepdims=True)
    return value / np.where(scale > 0, scale, 1)


def _unit(vector):
    scaled = _scaled(vector, -1)
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(length > 0, length, 1)


def normal_texture_frame(tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled=True):
    """Return T, B, mapped world normal and whether the map was applied.

    For surface shape (E,...), vertices append (3,3), UVs (3,2), and
    interpolated normals and sampled RGB append (3,). All use one float
    precision. Boolean enabled may be scalar or per surface. RGB decodes
    as 2*RGB-1, with green pointing along increasing V.

    Invalid surfaces or unusable normals return zeros. Disabled, missing,
    nonfinite or neutral-zero samples and singular frames return the unit
    geometric normal. Both fallback paths clear T, B and applied.
    """
    shape = valid.shape
    enabled = np.asarray(enabled)
    if not shape or sampled.shape != shape or enabled.shape not in ((), shape):
        raise ValueError("expected surface masks of shape (E,...)")
    if any(mask.dtype != np.bool_ for mask in (valid, sampled, enabled)):
        raise TypeError("valid, sampled and enabled must be boolean")
    if tri_vert.shape != shape + (3, 3) or tri_uv.shape != shape + (3, 2):
        raise ValueError("expected three world vertices and UV pairs per surface")
    if normal.shape != shape + (3,) or texture_rgb.shape != normal.shape:
        raise ValueError("expected a normal and RGB triple per surface")
    if normal.dtype not in (np.float32, np.float64) or not (
        tri_vert.dtype == tri_uv.dtype == normal.dtype == texture_rgb.dtype
    ):
        raise TypeError("geometry, UV and RGB must share float32 or float64 precision")

    surface = valid & np.isfinite(normal).all(axis=-1)
    geometric = _unit(np.where(surface[..., None], normal, 0))
    active = surface & enabled & sampled & np.isfinite(texture_rgb).all(axis=-1)
    active &= np.isfinite(tri_vert).all(axis=(-2, -1)) & np.isfinite(tri_uv).all(axis=(-2, -1))
    vertices = np.where(active[..., None, None], tri_vert, 0)
    coords = np.where(active[..., None, None], tri_uv, 0)
    edges = _scaled(vertices[..., 1:, :] - vertices[..., :1, :], (-2, -1))
    delta = _scaled(coords[..., 1:, :] - coords[..., :1, :], (-2, -1))
    first, second = edges[..., 0, :], edges[..., 1, :]
    directions = _scaled(delta, -1)
    du, dv = directions[..., 0], directions[..., 1]
    det = du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]
    area = np.sum(np.cross(_scaled(first, -1), _scaled(second, -1)) * geometric, axis=-1)
    eps = np.finfo(normal.dtype).eps
    active &= (np.abs(det) > eps) & (np.abs(area) > eps)

    along_u = (first * delta[..., 1, 1:] - second * delta[..., 0, 1:]) * np.sign(det)[..., None]
    perpendicular = _unit(np.cross(geometric, along_u))
    tangent = _unit(np.cross(perpendicular, geometric))
    bitangent = perpendicular * (np.sign(det) * np.sign(area))[..., None]
    local = 2 * np.where(active[..., None], texture_rgb, 0.5) - 1
    applied = active & np.any(local != 0, axis=-1)
    mapped = _unit(tangent * local[..., :1] + bitangent * local[..., 1:2] + geometric * local[..., 2:])
    use = applied[..., None]
    return NormalTextureFrame(np.where(use, tangent, 0), np.where(use, bitangent, 0),
                              np.where(use, mapped, geometric), applied)
