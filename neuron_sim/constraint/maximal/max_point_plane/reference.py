"""One bilateral point-on-plane row per maximal-coordinate pair."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class PointPlaneResult(NamedTuple):
    anchors: np.ndarray
    normal: np.ndarray
    distance: np.ndarray
    angular: np.ndarray
    speed: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_normal,
        beta, dt, valid) -> PointPlaneResult:
    """Project velocities without advancing poses or modifying the inputs.

    Body vectors (nenv, 2, 3) refer to the COM, with unit wxyz orientations.
    Anchors are local: a plane origin on body 0 and a point on body 1.
    The local unit normal belongs to body 0 and broadcasts to (nenv, 3).
    Velocities and inverse inertias are world-space. beta, positive dt and
    boolean valid broadcast to (nenv,). Fixed ends retain prescribed speeds.

    Distance is normal dot (point - origin). The pre-solve row has linear
    blocks (-normal, normal) and angular blocks measured at the point on
    both bodies, including rotation of the plane normal. The signed impulse
    on body 1 targets speed = -beta * distance / dt. Disabled or immovable
    rows keep their diagnostics and return zero impulse and unchanged speeds.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), batch) for value in (beta, dt))
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    axis = np.broadcast_to(np.asarray(local_normal, dtype=dtype), batch + (3,))
    normal = _math.rotate(axis, xquat[:, 0])
    arm = _math.rotate(local_anchor, xquat)
    reach = xpos[:, 1] - xpos[:, 0] + arm[:, 1]
    distance = _dot(normal, reach - arm[:, 0])
    angular = np.stack((np.cross(normal, reach), np.cross(arm[:, 1], normal)), axis=1)
    speed = _dot(normal, velocity[:, 1] - velocity[:, 0]) + _dot(angular, omega).sum(axis=1)
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, angular)
    response = inv_mass.sum(axis=1) * _dot(normal, normal) + _dot(angular, spin).sum(axis=1)
    solve = valid & (response > 0)
    bias = np.divide(beta * distance, dt, out=np.zeros_like(distance), where=solve)
    impulse = np.divide(-speed - bias, response, out=np.zeros_like(speed), where=solve)

    linear = np.stack((-normal, normal), axis=1)
    change = impulse[:, None, None]
    updated = np.where(solve[:, None, None] & (inv_mass[..., None] != 0),
                       velocity + change * inv_mass[..., None] * linear, velocity)
    rotated = np.where(solve[:, None, None] & (spin != 0), omega + change * spin, omega)
    return PointPlaneResult(xpos + arm, normal, distance, angular, speed, response, impulse, updated, rotated, ~solve)
