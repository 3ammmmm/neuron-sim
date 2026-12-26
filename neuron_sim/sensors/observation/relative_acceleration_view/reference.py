"""Second derivatives of body-fixed point observations in moving frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sensors.observation.relative_observation.reference import _ids


class RelativeAcceleration(NamedTuple):
    linacc: np.ndarray
    angacc: np.ndarray


def relative_acceleration_view(xpos, xquat, linvel, angvel, linacc, angacc,
                               ref_id, body_id, ref_point, body_point):
    """Return two (E, 3) derivatives expressed in reference axes.

    World-space states (E, B, 3) use ordinary velocities and accelerations
    at body origins, not spatial cvel/cacc. Unit wxyz quaternions (E, B, 4)
    map local axes to world. IDs are integer vectors (E,); points (E, 3)
    are fixed local offsets. A ref_id of -1 puts ref_point in fixed world
    axes. All floating inputs share one precision.
    """
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xpos.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 xpos (E, B, 3)")
    nenv, nbody, _ = xpos.shape
    for field, shape in ((xquat, (nenv, nbody, 4)), (linvel, xpos.shape), (angvel, xpos.shape),
                         (linacc, xpos.shape), (angacc, xpos.shape),
                         (ref_point, (nenv, 3)), (body_point, (nenv, 3))):
        if field.shape != shape or field.dtype != xpos.dtype:
            raise ValueError("inconsistent state or local point shape or precision")
    ref_id = _ids("ref_id", ref_id, -1, nbody, (nenv,))
    body_id = _ids("body_id", body_id, 0, nbody, (nenv,))
    rows = np.arange(nenv)

    def point_state(ids, point):
        pos, quat, vel, omega, acc, alpha = (
            field[rows, ids] for field in (xpos, xquat, linvel, angvel, linacc, angacc)
        )
        world = ids == -1
        for field in (pos, vel, omega, acc, alpha):
            field[world] = 0
        quat[world] = (1, 0, 0, 0)
        arm = _math.rotate(point, quat)
        tangent = np.cross(omega, arm)
        acc += np.cross(alpha, arm) + np.cross(omega, tangent)
        return pos + arm, vel + tangent, acc, omega, alpha, quat

    pos, vel, acc, omega, alpha, _ = point_state(body_id, body_point)
    base, speed, accel, spin, angular_acc, quat = point_state(ref_id, ref_point)
    offset = pos - base
    relative_vel = vel - speed - np.cross(spin, offset)
    linear = (acc - accel - np.cross(angular_acc, offset)
              - np.cross(spin, np.cross(spin, offset))
              - 2 * np.cross(spin, relative_vel))
    angular = alpha - angular_acc - np.cross(spin, omega - spin)
    linear[body_id == ref_id] = 0
    inverse = _math.quat_inv(quat)
    return RelativeAcceleration(_math.rotate(linear, inverse), _math.rotate(angular, inverse))
