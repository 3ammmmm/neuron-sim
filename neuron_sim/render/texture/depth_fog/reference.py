"""Linear-light fog along perspective raster rays."""

from typing import NamedTuple

import numpy as np


class DepthFog(NamedTuple):
    raster_geomid: np.ndarray
    raster_depth: np.ndarray
    distance: np.ndarray
    fog_distance: np.ndarray
    optical_depth: np.ndarray
    transmittance: np.ndarray
    inscatter_rgb: np.ndarray
    linear_rgb: np.ndarray


def depth_fog(cam_xpos, cam_xmat, pixel_dir, raster_depth, raster_geomid, linear_rgb, *,
              density, fog_rgb, background_rgb, far, falloff=0, height=0):
    """Integrate density * exp(-falloff * (world_z - height)) before display conversion.

    Depth and geomid are (E,C,...); local forward directions may omit E and
    need not be normalized. Camera positions and local-to-world rotations
    have shapes (E,C,3) and (E,C,3,3). Medium parameters are global, (C,)
    or (E,C), with a trailing 3 for colors. linear_rgb is per pixel.

    Distance ends at the hit or, for misses, the finite axial far plane.
    Only the fog path is capped at that plane; farther hits keep their RGB
    and identity. Zero falloff selects a homogeneous medium.
    """
    shape = raster_depth.shape
    dtype = raster_depth.dtype
    if len(shape) < 2 or raster_geomid.shape != shape or linear_rgb.shape != (*shape, 3):
        raise ValueError("expected (E,C,...) depth, matching IDs and RGB triples")
    if cam_xpos.shape != (*shape[:2], 3) or cam_xmat.shape != (*shape[:2], 3, 3):
        raise ValueError("expected a pose for each environment and camera")
    if pixel_dir.shape not in ((*shape[1:], 3), (*shape, 3)):
        raise ValueError("expected camera-local directions per pixel")
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (cam_xpos, cam_xmat, pixel_dir, linear_rgb)
    ) or raster_geomid.dtype.kind != 'i':
        raise TypeError("expected matching float32 or float64 inputs and signed integer IDs")
    if not np.isfinite(pixel_dir).all() or np.any(pixel_dir[..., 2] >= 0):
        raise ValueError("pixel directions must be finite and point toward camera -Z")

    pixels = (1,) * (len(shape) - 2)

    def parameter(value, tail=()):
        array = np.asarray(value, dtype=dtype)
        if array.shape not in (tail, shape[1:2] + tail, shape[:2] + tail) or not np.isfinite(array).all():
            raise ValueError("expected finite global or per-camera parameters")
        return np.broadcast_to(array, shape[:2] + tail).reshape(shape[:2] + pixels + tail)

    far, density, falloff, height = map(parameter, (far, density, falloff, height))
    if np.any(far < 0) or np.any(density < 0) or np.any(falloff < 0):
        raise ValueError("far, density and falloff must be nonnegative")
    source = parameter(fog_rgb, (3,))
    hit = raster_geomid >= 0
    base = np.where(hit[..., None], linear_rgb, parameter(background_rgb, (3,)))
    axial = np.where(hit, raster_depth, far)
    if not np.isfinite(axial).all() or np.any(axial < 0):
        raise ValueError("hit depth must be finite and nonnegative")

    ray = pixel_dir / -pixel_dir[..., 2:3]
    scale = np.linalg.norm(ray, axis=-1)
    distance = axial * scale
    extent = np.minimum(axial, far)
    fog_distance = extent * scale
    vertical = cam_xmat[..., 2, :].reshape(shape[:2] + pixels + (3,))
    rise = extent * np.sum(vertical * ray, axis=-1)
    start = cam_xpos[..., 2].reshape(shape[:2] + pixels) - height

    span = falloff * np.abs(rise)
    with np.errstate(under="ignore", over="ignore"):
        mean = np.divide(-np.expm1(-span), span, out=np.ones_like(span), where=span != 0)
        lower = start + np.minimum(rise, 0)
        factor = np.exp(-falloff * lower, out=np.zeros_like(lower), where=(density > 0) & (fog_distance > 0))
        optical_depth = density * fog_distance * mean * factor
        transmittance = np.exp(-optical_depth)
        inscatter = -np.expm1(-optical_depth[..., None]) * source
        color = transmittance[..., None] * base + inscatter
    return DepthFog(raster_geomid.copy(), raster_depth.copy(), distance, fog_distance, optical_depth,
                    transmittance, inscatter, color)
