"""One batched maximal-coordinate ball-joint velocity projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class BallJointResult(NamedTuple):
    anchors: np.ndarray
    error: np.ndarray
    relative_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, beta, dt, valid) -> BallJointResult:
    """Project one pair per environment, without advancing its pose.

    Body vectors are (nenv, 2, 3), unit wxyz quaternions (nenv, 2, 4).
    Positions and local offsets refer to the COM. Velocities and symmetric
    inverse inertias (nenv, 2, 3, 3) are world-space. Inverse masses are
    (nenv, 2); zero mass inverse AND zero inertia inverse fix an end, whose
    prescribed velocity still contributes. beta, positive dt and boolean
    valid broadcast to (nenv,).

    Error and initial point velocity are end 1 minus end 0. The impulse on
    end 1 solves K p = -relative_velocity - beta * error / dt, where response
    K is the inverse effective mass. Disabled or singular pairs retain their
    diagnostics, return no_response=True, zero impulse and unchanged speeds.
    A separate definiteness check rejects eigenvalues within roundoff of
    zero at the scale of the assembled terms. The solve itself is unshifted.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    error = anchors[:, 1] - anchors[:, 0]
    point_velocity = velocity + np.cross(omega, arm)
    relative = point_velocity[:, 1] - point_velocity[:, 0]

    identity = np.eye(3, dtype=dtype)
    skew = np.cross(identity, arm[..., None, :])
    angular = skew @ inv_inertia @ skew.swapaxes(-1, -2)
    translation = inv_mass.sum(axis=1)
    response = angular.sum(axis=1) + translation[:, None, None] * identity

    arm_squared = np.sum(arm * arm, axis=-1)
    scale = translation + np.sum(arm_squared * np.max(np.abs(inv_inertia), axis=(-2, -1)), axis=1)
    scaled = response / np.where(scale > 0, scale, 1)[:, None, None]
    _, singular = _chol.factor(scaled - 3 * np.finfo(dtype).eps * identity)
    inactive = ~valid | singular
    lower, failed = _chol.factor(np.where(inactive[:, None, None], identity, response))
    inactive |= failed
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=~inactive)
    rhs = -relative - gain[:, None] * error
    impulse = _chol.solve(np.where(inactive[:, None, None], identity, lower), np.where(inactive[:, None], 0, rhs))

    pair = np.stack((-impulse, impulse), axis=1)
    updated = velocity + inv_mass[..., None] * pair
    spin = omega + np.einsum('ebij,ebj->ebi', inv_inertia, np.cross(arm, pair))
    return BallJointResult(anchors, error, relative, response, impulse, updated, spin, inactive)
