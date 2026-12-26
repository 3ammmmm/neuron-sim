"""Instantaneous world motion of rigidly attached boundary points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.exchange.coupling_point_motion.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math


class Motion(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_valid: np.ndarray


def run(xpos, xquat, body_ipos, body_velocity, omega, body_id, local_anchor, valid, active):
    """Sample one frame without advancing bodies or media.

    Body states are (env, body, xyz), with unit wxyz body-to-world xquat.
    xpos is the world body origin. body_ipos and local_anchor are measured
    from that origin in body axes. For COM-origin exchanges set body_ipos
    to zero. body_velocity is world COM velocity and omega is world spin,
    not free-joint qvel. Stationary supports supply zero velocities.

    body_id addresses body slots per (env, point). Local anchors and masks
    may be shared across environments. Invalid, released or missing slots
    yield zero vectors and a false point_valid, without reading body data.
    """
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xquat.shape != xpos.shape[:2] + (4,):
        raise ValueError('expected batched body positions and quaternions')
    if body_velocity.shape != xpos.shape or omega.shape != xpos.shape:
        raise ValueError('expected one linear and angular velocity per body')
    if body_id.ndim != 2 or len(body_id) != len(xpos):
        raise ValueError('expected (env, point) body slots')
    shape = body_id.shape
    body_ipos = np.broadcast_to(body_ipos, xpos.shape)
    local_anchor = np.broadcast_to(local_anchor, shape + (3,))
    valid, active = np.broadcast_to(valid, shape), np.broadcast_to(active, shape)
    if body_id.dtype.kind not in 'iu' or valid.dtype != bool or active.dtype != bool:
        raise TypeError('expected integer slots and boolean masks')
    if xpos.dtype not in (np.float32, np.float64) or any(
        field.dtype != xpos.dtype for field in (xquat, body_ipos, body_velocity, omega, local_anchor)
    ):
        raise TypeError('expected matching float32 or float64 inputs')

    enabled = valid & active & (body_id >= 0) & (body_id < xpos.shape[1])
    points = np.nonzero(enabled)
    bodies = points[0], body_id[points]
    anchor = local_anchor[points]
    orientation = xquat[bodies]
    arm = _math.rotate(anchor - body_ipos[bodies], orientation)
    position = np.zeros_like(local_anchor)
    velocity = np.zeros_like(local_anchor)
    position[points] = xpos[bodies] + _math.rotate(anchor, orientation)
    velocity[points] = body_velocity[bodies] + np.cross(omega[bodies], arm)
    return Motion(position, velocity, enabled)
