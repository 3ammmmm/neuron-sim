"""One bilateral gear constraint between two maximal-coordinate joints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class GearJointResult(NamedTuple):
    coordinate: np.ndarray
    speed: np.ndarray
    position_error: np.ndarray
    velocity_error: np.ndarray
    effective_mass: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    committed: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id, local_axis, hinge,
        ratio, reference, beta, dt, valid) -> GearJointResult:
    """Enforce q[0] + ratio * q[1] - reference = 0 without integrating poses.

    COM vectors (env, body, 3), unit wxyz orientations, inverse inertia and
    inverse mass use world coordinates. Static body_id (joint, end) indexes
    two pairs. Local anchors broadcast to (env, 2, 2, 3), unit axes in end
    zero to (env, 2, 3), boolean hinge to (env, 2), scalars to (env,).
    Slides project end-one minus end-zero anchor separation on the moving
    axis. Hinges measure relative twist in (-pi, pi] from aligned frames.

    Diagnostics precede the impulse. Disabled, undefined twist or immobile
    rows return zero mass and impulse and keep the prescribed velocities.
    A solvable row with zero correction still commits.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    body_id = np.asarray(body_id)
    if body_id.shape != (2, 2) or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two pairs of integer body indices')
    if np.any((body_id < 0) | (body_id >= xpos.shape[1])) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct in-range bodies per joint')
    batch = (len(xpos),)
    hinge = np.broadcast_to(hinge, batch + (2,))
    valid = np.broadcast_to(valid, batch)
    if hinge.dtype != np.bool_ or valid.dtype != np.bool_:
        raise ValueError('expected boolean hinge and valid')
    ratio, reference, beta, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                                  for value in (ratio, reference, beta, dt))
    if np.any(valid & (dt <= 0)):
        raise ValueError('expected positive dt')

    base, tip = body_id.T
    local_axis = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (2, 3))
    axis = _math.rotate(local_axis, xquat[:, base])
    arm = _math.rotate(np.asarray(local_anchor, dtype=dtype), xquat[:, body_id])
    reach = xpos[:, tip] - xpos[:, base] + arm[:, :, 1]
    slide = _dot(axis, reach - arm[:, :, 0])

    relative = _math.quat_mul(_math.quat_inv(xquat[:, base]), xquat[:, tip])
    real = relative[..., 0]
    axial = _dot(relative[..., 1:], local_axis)
    angle = 2 * np.arctan2(np.where(real < 0, -axial, axial), np.abs(real))
    norm = real * real + axial * axial
    angle = np.where(real == 0, np.pi, angle)
    angle = np.where(norm > 0, angle, 0)
    coordinate = np.where(hinge, angle, slide)
    total_axis = axis + _math.rotate(local_axis, xquat[:, tip])
    twist = np.divide(total_axis, 2 * norm[..., None], out=np.zeros_like(axis), where=norm[..., None] > 0)

    linear = np.where(hinge[..., None], 0, axis)
    start = np.where(hinge[..., None], twist, np.cross(reach, axis))
    end = np.where(hinge[..., None], twist, np.cross(arm[:, :, 1], axis))
    speed = (_dot(linear, velocity[:, tip] - velocity[:, base])
             + _dot(end, omega[:, tip]) - _dot(start, omega[:, base]))
    weights = np.stack((np.ones_like(ratio), ratio), axis=1)
    position_error = _dot(weights, coordinate) - reference
    velocity_error = _dot(weights, speed)

    force = np.zeros_like(velocity)
    torque = np.zeros_like(omega)
    for joint, (first, second) in enumerate(body_id):
        weight = weights[:, joint, None]
        force[:, first] -= weight * linear[:, joint]
        force[:, second] += weight * linear[:, joint]
        torque[:, first] -= weight * start[:, joint]
        torque[:, second] += weight * end[:, joint]

    move = inv_mass[..., None] * force
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    response = (_dot(force, move) + _dot(torque, spin)).sum(axis=1)
    undefined = np.any(hinge & (norm == 0) & (weights != 0), axis=1)
    committed = valid & ~undefined & (response > 0)
    mass = np.divide(1, response, out=np.zeros_like(response), where=committed)
    bias = np.divide(beta * position_error, dt, out=np.zeros_like(dt), where=committed)
    impulse = -mass * (velocity_error + bias)
    scale = impulse[:, None, None]
    return GearJointResult(coordinate, speed, position_error, velocity_error, mass, impulse,
                           velocity + scale * move, omega + scale * spin, committed)
