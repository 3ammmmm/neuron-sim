"""Binds the rendered depth images of the step to depth_point_view: point clouds per camera in a chosen frame."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames


def image_size(cam_resolution):
    """``(width, height)`` in pixels, one resolution for all cameras of the model."""
    if not len(cam_resolution):
        raise ValueError('the model has no camera')
    width, height = (int(size) for size in np.asarray(cam_resolution)[0])
    return width, height


def camera_intrinsics(cam_fovy, cam_resolution, cam_projection, dtype):
    """Pinhole ``(fx, fy, cx, cy)`` per camera ``(ncam, 4)`` and the image ``width``, ``height`` of the model.

    These are the cameras as the raster images them: square pixels of focal length
    ``height / (2 tan(fovy / 2))``, the principal point at the image centre, one resolution for all
    cameras. A model without cameras, or with an orthographic camera, has no default.
    """
    width, height = image_size(cam_resolution)
    if np.any(np.asarray(cam_projection) != 0):
        raise ValueError('an orthographic camera has no pinhole intrinsics; pass intrinsics')
    focal = height / (2 * np.tan(np.deg2rad(np.asarray(cam_fovy, np.float64)) / 2))
    centre = np.ones_like(focal)
    lens = np.stack((focal, focal, centre * width / 2, centre * height / 2), axis=-1).astype(dtype)
    return lens, width, height


def run(depth, geomid, cam_xpos, cam_xmat, xpos, xmat, cam_fovy, cam_resolution, cam_projection, device, *,
        capacity=None, reference=None, intrinsics=None, selected=None, depth_min=0, depth_max=np.inf,
        sim=None):
    """Unproject ``raster_depth`` ``(nenv, ncam, height, width)`` with ``depth_point_view``.

    The images are those the render topic published in the last step (``Options(lighting=True)`` or a
    textured frame); their depth is axial. ``reference`` is a body (id or name) whose current frame the
    points are given in (world when None); an id outside ``[0, nbody)`` (``-1`` included) raises
    ``OutOfRangeError``. ``intrinsics`` defaults to the model's cameras
    (:func:`camera_intrinsics`), ``capacity`` to every pixel of a frame, ``selected`` to the pixels the
    raster hit (``raster_geomid >= 0``). Returns ``DepthPointView``; nothing is written.
    """
    dtype = depth.dtype
    if intrinsics is None:
        intrinsics = camera_intrinsics(cam_fovy, cam_resolution, cam_projection, dtype)[0]
    if capacity is None:
        capacity = depth.shape[2] * depth.shape[3]
    if selected is None:
        selected = geomid >= 0
    ref_xpos = ref_xmat = None
    if reference is not None:
        body = _frames.element_ids('body', reference, xpos.shape[1], None if sim is None else sim._model)
        if body.ndim:
            from neuron_sim.errors import InvalidTypeError
            raise InvalidTypeError(f'depth_point_view: reference is one body (an id or a name), got shape {body.shape}')
        ref_xpos, ref_xmat = xpos[:, int(body)], xmat[:, int(body)]
    return ops.run('depth_point_view', depth, cam_xpos, cam_xmat, np.asarray(intrinsics, dtype), int(capacity),
                   ray_distance=False, selected=np.asarray(selected), depth_min=depth_min, depth_max=depth_max,
                   ref_xpos=ref_xpos, ref_xmat=ref_xmat, device=device)
