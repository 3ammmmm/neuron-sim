"""Binds the simulation's cameras to external_camera_packet: view and projection matrices for an external renderer."""

import numpy as np

from neuron_sim import ops


def camera_optics(cam_fovy, cam_resolution, cam_projection, dtype):
    """Per-camera intrinsics ``(fx, fy, cx, cy)``, viewport ``(0, 0, width, height)`` and orthographic flags.

    A perspective camera has focal length ``height / (2 tan(fovy / 2))`` pixels, the pitch the raster uses;
    an orthographic camera has ``height / fovy`` pixels per world unit. The principal point is the image
    centre and the viewport is the whole raster image.
    """
    fovy = np.asarray(cam_fovy, np.float64)
    width, height = np.asarray(cam_resolution, np.float64).T
    orthographic = np.asarray(cam_projection) != 0
    focal = np.where(orthographic, height / np.where(orthographic, fovy, 1),
                     height / (2 * np.tan(np.deg2rad(fovy) / 2)))
    lens = np.stack((focal, focal, width / 2, height / 2), axis=-1).astype(dtype)
    viewport = np.stack((np.zeros_like(width), np.zeros_like(height), width, height), axis=-1).astype(dtype)
    return lens, viewport, orthographic


def run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *, near, far, intrinsics=None,
        viewport=None, orthographic=None, reverse_z=False):
    """``external_camera_packet`` of every camera of every environment at the current poses.

    ``intrinsics``, ``viewport`` and ``orthographic`` default to the model's cameras (``cam_fovy``,
    ``cam_resolution``, ``cam_projection``, see :func:`camera_optics`); ``near`` and ``far`` are the clip
    distances, broadcast to ``(nenv, ncam)``. Returns the operator's ``CameraPacket``.
    """
    dtype = cam_xpos.dtype
    shape = cam_xpos.shape[:2]
    lens, window, flags = camera_optics(cam_fovy, cam_resolution, cam_projection, dtype)
    if intrinsics is not None:
        lens = np.asarray(intrinsics, dtype)
    if viewport is not None:
        window = np.asarray(viewport, dtype)
    if orthographic is not None:
        flags = np.asarray(orthographic, bool)
    return ops.run('external_camera_packet', cam_xpos, cam_xmat, np.broadcast_to(lens, (*shape, 4)),
                   np.broadcast_to(window, (*shape, 4)), near, far, device=device,
                   orthographic=np.broadcast_to(flags, shape), reverse_z=np.asarray(reverse_z, bool))
