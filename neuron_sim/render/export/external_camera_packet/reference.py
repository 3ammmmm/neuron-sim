"""Batched, column-vector camera transforms for external renderers."""

from typing import NamedTuple

import numpy as np


class CameraPacket(NamedTuple):
    view: np.ndarray
    projection: np.ndarray
    view_projection: np.ndarray
    inverse_view: np.ndarray
    inverse_projection: np.ndarray
    inverse_view_projection: np.ndarray
    ndc_to_pixel: np.ndarray
    pixel_to_ndc: np.ndarray
    valid: np.ndarray


def external_camera_packet(cam_xpos, cam_xmat, intrinsics, viewport, near, far, *,
                           orthographic=False, reverse_z=False) -> CameraPacket:
    """Build (E,C,4,4) transforms and a boolean (E,C) validity mask.

    cam_xpos (E,C,3) and cam_xmat (E,C,3,3) locate a rigid camera in world
    space, looking down local -Z with +Y up. Other arguments broadcast over
    (E,C). Viewport (left,top,width,height) uses top-left pixel edges, +Y down.
    Intrinsics (fx,fy,cx,cy) are viewport-local pixels; orthographic focal
    scales are pixels per world unit. Pixel centres are at half-integers.

    Divide projection @ view @ world by clip w to obtain NDC (XY in [-1,1]).
    ndc_to_pixel preserves depth: positive near < far map to 0 and 1, or
    1 and 0 with reverse_z. Unproject with inverse_view_projection @
    pixel_to_ndc @ (u,v,depth,1), then divide by w. Invalid rows are zero.
    """
    shape = cam_xpos.shape[:2]
    dtype = cam_xpos.dtype
    if cam_xpos.shape != (*shape, 3) or len(shape) != 2 or cam_xmat.shape != (*shape, 3, 3):
        raise ValueError('expected cam_xpos (E,C,3) and cam_xmat (E,C,3,3)')
    if dtype not in (np.float32, np.float64) or cam_xmat.dtype != dtype:
        raise TypeError('camera poses must share float32 or float64 precision')
    if np.asarray(orthographic).dtype != bool or np.asarray(reverse_z).dtype != bool:
        raise TypeError('orthographic and reverse_z must be boolean')
    ortho = np.broadcast_to(orthographic, shape)
    reverse = np.broadcast_to(reverse_z, shape)
    near = np.broadcast_to(np.asarray(near, dtype), shape)
    far = np.broadcast_to(np.asarray(far, dtype), shape)
    if np.shape(intrinsics)[-1:] != (4,) or np.shape(viewport)[-1:] != (4,):
        raise ValueError('intrinsics and viewport must end in four components')
    lens = np.broadcast_to(np.asarray(intrinsics, dtype), (*shape, 4))
    rect = np.broadcast_to(np.asarray(viewport, dtype), (*shape, 4))
    fx, fy, cx, cy = np.moveaxis(lens, -1, 0)
    left, top, width, height = np.moveaxis(rect, -1, 0)

    valid = np.isfinite(cam_xpos).all(-1) & np.isfinite(cam_xmat).all((-2, -1))
    valid &= np.isfinite(lens).all(-1) & np.isfinite(rect).all(-1)
    valid &= (fx > 0) & (fy > 0) & (width > 0) & (height > 0)
    valid &= (near > 0) & (far > near) & np.isfinite(far)
    identity = np.eye(4, dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        rotation = cam_xmat.swapaxes(-1, -2)
        gram = rotation @ cam_xmat
        valid &= (abs(gram - identity[:3, :3]) <= 16 * np.finfo(dtype).eps).all((-2, -1))
        valid &= (np.cross(rotation[..., 0, :], rotation[..., 1, :]) * rotation[..., 2, :]).sum(-1) > 0

        view = np.broadcast_to(identity, (*shape, 4, 4)).copy()
        inverse_view = view.copy()
        view[..., :3, :3] = rotation
        view[..., :3, 3] = -(rotation @ cam_xpos[..., None])[..., 0]
        inverse_view[..., :3, :3] = cam_xmat
        inverse_view[..., :3, 3] = cam_xpos

        window = np.zeros_like(view)
        window[..., 0, 0] = width / 2
        window[..., 1, 1] = -height / 2
        window[..., 0, 3] = left + width / 2
        window[..., 1, 3] = top + height / 2
        window[..., 2, 2] = window[..., 3, 3] = 1
        inverse_window = window.copy()
        inverse_window[..., 0, 0] = 2 / width
        inverse_window[..., 1, 1] = -2 / height
        inverse_window[..., 0, 3] = -1 - 2 * left / width
        inverse_window[..., 1, 3] = 1 + 2 * top / height

        projection = np.zeros_like(view)
        projection[..., 3, 2] = -(~ortho).astype(dtype)
        projection[..., 3, 3] = ortho
        scale = np.stack((2 * fx / width, 2 * fy / height), -1)
        offset = np.stack((2 * cx / width - 1, 1 - 2 * cy / height), -1)
        projection[..., 0, 0], projection[..., 1, 1] = scale[..., 0], scale[..., 1]
        projection[..., :2, 2:] = offset[..., None] * projection[..., 3:4, 2:]
        span = far - near
        slope = np.where(reverse, near, -far) / span
        intercept = (far / span) * np.where(reverse, near, -near)
        signed_span = np.where(reverse, span, -span)
        projection[..., 2, 2] = np.where(ortho, 1 / signed_span, slope)
        projection[..., 2, 3] = np.where(ortho, np.where(reverse, far, -near) / span, intercept)

        inverse = np.zeros_like(view)
        inverse[..., 0, 0], inverse[..., 1, 1] = 1 / scale[..., 0], 1 / scale[..., 1]
        inverse[..., :2, 3] = -offset / scale
        inverse[..., 2, 2] = np.where(ortho, signed_span, 0)
        inverse[..., 2, 3] = np.where(ortho, np.where(reverse, -far, -near), -1)
        inverse[..., 3, 2] = np.where(ortho, 0, 1 / intercept)
        inverse[..., 3, 3] = np.where(ortho, 1, slope / intercept)

        matrices = (view, projection, projection @ view, inverse_view, inverse,
                    inverse_view @ inverse, window, inverse_window)
    for matrix in matrices:
        valid &= np.isfinite(matrix).all((-2, -1))
    for matrix in matrices:
        matrix[~valid] = 0
    return CameraPacket(*matrices, valid)
