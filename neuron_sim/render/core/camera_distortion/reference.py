"""Brown-Conrady lens warp of batched pinhole raster outputs."""

from typing import NamedTuple

import numpy as np


class DistortedFrame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    geomid: np.ndarray
    valid: np.ndarray
    source_xy: np.ndarray


def _camera_field(field, shape, size, dtype):
    if field.shape not in ((shape[1], size), (*shape[:2], size)):
        raise ValueError(f"expected (C,{size}) or (E,C,{size}) camera parameters")
    if field.dtype != dtype:
        raise TypeError("camera and raster precision must match")
    return np.moveaxis(field, -1, 0)[..., None, None]


def _inverse(shape, intrinsics, coefficients, dtype):
    height, width = shape[-2:]
    fx, fy, cx, cy = _camera_field(intrinsics, shape, 4, dtype)
    k1, k2, p1, p2, k3 = _camera_field(coefficients, shape, 5, dtype)
    col = np.arange(width, dtype=dtype) + 0.5
    row = np.arange(height, dtype=dtype)[:, None] + 0.5
    target_x, target_y = (col - cx) / fx, (row - cy) / fy
    src_x, src_y = target_x, target_y
    good = (fx > 0) & (fy > 0) & np.isfinite(fx) & np.isfinite(fy)
    eps = 16 * np.finfo(dtype).eps
    for step in range(11):
        radius2 = src_x**2 + src_y**2
        radial = radius2 * (k1 + radius2 * (k2 + radius2 * k3))
        slope = 2 * (k1 + radius2 * (2 * k2 + 3 * k3 * radius2))
        cross = 2 * (p1 * src_y + p2 * src_x)
        scale = 1 + radial + cross
        err_x = (src_x - target_x) + src_x * (radial + cross) + p2 * radius2
        err_y = (src_y - target_y) + src_y * (radial + cross) + p1 * radius2
        jxx = scale + slope * src_x**2 + 4 * p2 * src_x
        jyy = scale + slope * src_y**2 + 4 * p1 * src_y
        jxy = slope * src_x * src_y + 2 * (p1 * src_x + p2 * src_y)
        det = jxx * jyy - jxy**2
        good = good & (jxx > 0) & (det > eps) & np.isfinite(det)
        if step == 10:
            break
        src_x = src_x - (jyy * err_x - jxy * err_y) / det
        src_y = src_y - (jxx * err_y - jxy * err_x) / det

    good &= (abs(err_x) <= eps * (1 + abs(target_x))) & (abs(err_y) <= eps * (1 + abs(target_y)))
    pixel_x = col + fx * (src_x - target_x)
    pixel_y = row + fy * (src_y - target_y)
    good &= (pixel_x >= 0.5) & (pixel_x <= width - 0.5) & (pixel_y >= 0.5) & (pixel_y <= height - 0.5)
    return np.where(good, pixel_x, 0.5), np.where(good, pixel_y, 0.5), good


def camera_distortion(rgb, depth, geomid, valid, intrinsics, coefficients):
    """Gather an (E,C,H,W) frame using ten Newton steps per output centre.

    Intrinsics (fx,fy,cx,cy) in pixels and coefficients (k1,k2,p1,p2,k3)
    have leading axes (C,) or (E,C). Coordinates increase right and down
    from the top left edge; source_xy uses centres (col+.5,row+.5).
    Reject nonpositive focal lengths, nonfinite, folded or unconverged
    mappings and locations outside the outer centres. Nearest depth, ID
    and validity travel together (ties right/down); RGB is bilinear with
    missing taps black. Invalid outputs have zero RGB and source_xy, -1
    depth and ID, and False validity.
    """
    shape, dtype = valid.shape, rgb.dtype
    if len(shape) != 4 or min(shape[-2:]) < 1 or depth.shape != shape or geomid.shape != shape:
        raise ValueError("expected matching (E,C,H,W) depth, geomid and validity with nonempty images")
    if rgb.shape != (*shape, 3):
        raise ValueError("expected one RGB triple per pixel")
    if dtype not in (np.float32, np.float64) or depth.dtype != dtype:
        raise TypeError("expected matching float32 or float64 RGB and depth")
    if geomid.dtype.kind != 'i' or valid.dtype != np.bool_:
        raise TypeError("expected signed integer geomid and boolean valid")

    with np.errstate(all='ignore'):
        pixel_x, pixel_y, inside = _inverse(shape, intrinsics, coefficients, dtype)
    env, cam = np.ogrid[:shape[0], :shape[1]]
    batch = env[..., None, None], cam[..., None, None]
    nearest = (*batch, pixel_y.astype(np.intp), pixel_x.astype(np.intp))
    present = valid & (geomid >= 0) & (depth > 0) & np.isfinite(depth) & np.isfinite(rgb).all(axis=-1)
    hit = inside & present[nearest]
    colors = np.where(present[..., None], rgb, 0)
    left, top = np.floor(pixel_x - 0.5), np.floor(pixel_y - 0.5)
    du = (pixel_x - 0.5 - left)[..., None]
    dv = (pixel_y - 0.5 - top)[..., None]
    col, row = left.astype(np.intp), top.astype(np.intp)
    right = np.minimum(col + 1, shape[-1] - 1)

    def horizontal(index):
        return colors[*batch, index, col] * (1 - du) + colors[*batch, index, right] * du

    filtered = horizontal(row) * (1 - dv) + horizontal(np.minimum(row + 1, shape[-2] - 1)) * dv
    return DistortedFrame(np.where(hit[..., None], filtered, 0), np.where(hit, depth[nearest], -1),
                          np.where(hit, geomid[nearest], -1), hit,
                          np.where(hit[..., None], np.stack((pixel_x, pixel_y), axis=-1), 0))
