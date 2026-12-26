"""Point-light irradiance from tabulated angular intensities."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.material_lighting.reference import _unit


class ProfileShading(NamedTuple):
    intensity: np.ndarray
    per_light: np.ndarray
    irradiance: np.ndarray


def _sample(profile, local):
    count, height, width = profile.shape
    axis_x, axis_y, axis_z = np.moveaxis(local, -1, 0)
    radius = np.hypot(axis_x, axis_y)
    radius = np.where(radius <= np.finfo(local.dtype).eps, 0, radius)
    azimuth = np.where(radius == 0, 0, np.arctan2(axis_y, axis_x))
    polar = np.arctan2(radius, axis_z)
    column = azimuth / (2 * np.pi) * width
    row = (polar / np.pi * (height - 1)).clip(0, height - 1)
    left = np.floor(column).astype(np.intp)
    top = row.astype(np.intp)
    horizontal = column - left.astype(column.dtype)
    vertical = row - top.astype(row.dtype)
    lamps = np.arange(count)

    def scanline(index):
        first = profile[lamps, index, left % width]
        second = profile[lamps, index, (left + 1) % width]
        return (1 - horizontal) * first + horizontal * second

    return (1 - vertical) * scanline(top) + vertical * scanline(np.minimum(top + 1, height - 1))


def shade(pnt, normal, valid, *, light_xpos, light_xmat, profile, light_valid=True):
    """Return sampled intensity, incident irradiance per light and its sum.

    World points and normals append 3 to boolean valid (E,...). Light
    positions (E,L,3) and local-to-world rotations (E,L,3,3) vary by
    environment; light_valid broadcasts to (E,L). All floats share dtype.
    Scalar profile (L,H,W) spans polar angles [0,pi] from local +Z by row
    and periodic azimuth [0,2pi) from +X toward +Y by column. Both poles
    use column zero. A singleton axis is constant. Intensity and per_light
    append L to valid.shape; irradiance has valid.shape. Backfaces retain
    the intensity sample but receive no light.
    """
    shape = valid.shape
    if not shape or pnt.shape != (*shape, 3) or normal.shape != pnt.shape:
        raise ValueError('expected world points and normals per receiver')
    if profile.ndim != 3 or not all(profile.shape[1:]):
        raise ValueError('expected profile (L,H,W) with nonempty angular axes')
    lights = (shape[0], profile.shape[0])
    if light_xpos.shape != (*lights, 3) or light_xmat.shape != (*lights, 3, 3):
        raise ValueError('expected a position and rotation per environment and light')
    fields = (normal, light_xpos, light_xmat, profile)
    if pnt.dtype not in (np.float32, np.float64) or any(field.dtype != pnt.dtype for field in fields):
        raise TypeError('expected shared float32 or float64 precision')
    if valid.dtype != np.bool_ or np.asarray(light_valid).dtype != np.bool_:
        raise TypeError('expected boolean masks')

    active = np.broadcast_to(light_valid, lights) & np.isfinite(light_xpos).all(axis=-1)
    active &= np.isfinite(light_xmat).all(axis=(-2, -1)) & np.isfinite(profile).all(axis=(1, 2))
    rotation = np.where(active[..., None, None], light_xmat, 0)
    active &= np.linalg.det(rotation) > 0
    hit = valid & np.isfinite(pnt).all(axis=-1) & np.isfinite(normal).all(axis=-1)
    layout = (shape[0],) + (1,) * (valid.ndim - 1) + (lights[1],)
    source = np.where(active[..., None], light_xpos, 0).reshape(*layout, 3)
    ray, distance = _unit(np.where(hit[..., None], pnt, 0)[..., None, :] - source)
    local = np.einsum('e...li,elij->e...lj', ray, rotation)
    enabled = hit[..., None] & active.reshape(layout) & (distance > 0)
    sample = _sample(np.where(np.isfinite(profile), profile, 0), local)
    intensity = np.where(enabled, sample, 0)
    unit_normal, _ = _unit(np.where(hit[..., None], normal, 0))
    cosine = -np.sum(ray * unit_normal[..., None, :], axis=-1)
    per_light = np.divide(intensity * cosine.clip(0, 1), distance**2,
                          out=np.zeros_like(intensity), where=enabled)
    return ProfileShading(intensity, per_light, per_light.sum(axis=-1))
