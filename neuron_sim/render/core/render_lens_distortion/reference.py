"""Brown-Conrady sampling maps for external camera images."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class LensMap(NamedTuple):
    sample_xy: np.ndarray
    ray: np.ndarray
    valid: np.ndarray


def _project(right, up, coefficients):
    k1, k2, p1, p2, k3 = coefficients
    radius2 = right * right + up * up
    radial = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
    slope = 2 * (k1 + radius2 * (2 * k2 + 3 * k3 * radius2))
    scale = radial + 2 * (p1 * up + p2 * right)
    horizontal = right * scale + p2 * radius2
    vertical = up * scale + p1 * radius2
    jxx = scale + slope * right * right + 4 * p2 * right
    jyy = scale + slope * up * up + 4 * p1 * up
    jxy = slope * right * up + 2 * (p1 * right + p2 * up)
    return horizontal, vertical, jxx, jxy, jyy


def _map(target_x, target_y, coefficients, inverse):
    right, up = target_x, target_y
    tolerance = 16 * np.finfo(right.dtype).eps
    valid = np.ones(right.shape, bool)
    steps = 10 if inverse else 0
    for step in range(steps + 1):
        horizontal, vertical, jxx, jxy, jyy = _project(right, up, coefficients)
        determinant = jxx * jyy - jxy * jxy
        scale = np.maximum(1, np.maximum(np.abs(jxx), np.abs(jyy)))
        valid &= np.isfinite(determinant) & (jxx > 0) & (determinant > tolerance * scale**2)
        if not inverse:
            return horizontal, vertical, valid
        residual_x = horizontal - target_x
        residual_y = vertical - target_y
        if step == steps:
            valid &= np.abs(residual_x) <= tolerance * (1 + np.abs(target_x))
            valid &= np.abs(residual_y) <= tolerance * (1 + np.abs(target_y))
            return right, up, valid
        divisor = np.where(valid, determinant, 1)
        right = np.where(valid, right - (jyy * residual_x - jxy * residual_y) / divisor, 0)
        up = np.where(valid, up - (jxx * residual_y - jxy * residual_x) / divisor, 0)


def render_lens_distortion(intrinsics, coefficients, width, height, enabled=True, *, inverse=True) -> LensMap:
    """Build (E,C,H,W) sampling maps, with trailing xy and unit xyz axes.

    intrinsics (E,C,4) are float32/64 (fx,fy,cx,cy) in pixels from the
    top-left corner. Coefficients (k1,k2,p1,p2,k3) and enabled broadcast
    over views. Distortion acts in camera coordinates (+X right, +Y up).

    By default each distorted pixel center samples the pinhole image via
    ten Newton steps. inverse=False maps ideal centers to distorted samples.
    In both cases ray is the ideal camera direction toward -Z. Require the
    positive-definite local branch, inverse closure and samples inside
    [0,width) x [0,height). Invalid and disabled outputs are zero.
    """
    calibration = np.asarray(intrinsics)
    dtype = calibration.dtype
    if calibration.ndim != 3 or calibration.shape[-1] != 4 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 (E,C,4) intrinsics')
    if any(not isinstance(size, (int, np.integer)) or size <= 0 for size in (width, height)):
        raise ValueError('expected positive integer image dimensions')
    views = calibration.shape[:2]
    distortion = np.asarray(coefficients, dtype)
    if distortion.shape[-1:] != (5,):
        raise ValueError('expected (k1,k2,p1,p2,k3) coefficients')
    distortion = np.broadcast_to(distortion, (*views, 5))
    active = np.broadcast_to(np.asarray(enabled, bool), views)
    active = active & np.isfinite(calibration).all(-1) & (calibration[..., :2] > 0).all(-1)
    active &= np.isfinite(distortion).all(-1)
    calibration = np.where(active[..., None], calibration, dtype.type(1))
    distortion = np.where(active[..., None], distortion, 0)
    fx, fy, cx, cy = np.moveaxis(calibration, -1, 0)[..., None, None]
    parameters = np.moveaxis(distortion, -1, 0)[..., None, None]
    row, column = np.indices((height, width), dtype=dtype) + .5
    with np.errstate(over='ignore', invalid='ignore'):
        right, up = (column - cx) / fx, (cy - row) / fy
        mapped_x, mapped_y, valid = _map(right, up, parameters, inverse)
        identity = (distortion == 0).all(-1)[..., None, None]
        sample_x = np.where(identity, column, cx + fx * mapped_x)
        sample_y = np.where(identity, row, cy - fy * mapped_y)
        valid &= active[..., None, None] & (sample_x >= 0) & (sample_x < width)
        valid &= (sample_y >= 0) & (sample_y < height)
        if inverse:
            right, up = mapped_x, mapped_y
        direction = np.stack((right, up, -np.ones_like(up)), axis=-1)
        ray, length = _math.normalize_with_norm(direction)
        valid &= np.isfinite(length)
    samples = np.stack((sample_x, sample_y), axis=-1)
    return LensMap(np.where(valid[..., None], samples, 0), np.where(valid[..., None], ray, 0), valid)
