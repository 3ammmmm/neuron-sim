"""One projected velocity-motor update per maximal-coordinate pair."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class MotorResult(NamedTuple):
    coordinate: np.ndarray
    speed: np.ndarray
    active: np.ndarray
    response: np.ndarray
    budget: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    work: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
        limits, reference, target_speed, max_force, dt, valid, impulse=0) -> MotorResult:
    """Drive body 1 relative to body 0 along body 0's local unit axis.

    As in maximal_joint_limit, COM vectors are (nenv, 2, 3), anchors local,
    unit quaternions wxyz, velocities and inverse inertias world-space.
    Hinge twist is nearest reference in radians; slide uses the rotating
    axis. Scalars broadcast per environment. limits and active are lower,
    upper. At or beyond a stop only inward net motor impulse is allowed.

    max_force is torque for hinges. Start a step at zero impulse; within
    the step pass the signed total already present in incoming velocities.
    Only delta is applied. Work uses the mean pre/post axial speed. A
    disabled or unresponsive row clears its seed without applying recoil.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    hinge, valid = (np.broadcast_to(flag, batch) for flag in (hinge, valid))
    if hinge.dtype != np.bool_ or valid.dtype != np.bool_:
        raise ValueError('expected boolean hinge and valid')
    local_axis = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (3,))
    limits = np.broadcast_to(np.asarray(limits, dtype=dtype), batch + (2,))
    reference, target_speed, max_force, dt, impulse = (
        np.broadcast_to(np.asarray(value, dtype=dtype), batch)
        for value in (reference, target_speed, max_force, dt, impulse)
    )
    if np.any(valid & ((dt <= 0) | (max_force < 0) | (limits[:, 0] > limits[:, 1]))):
        raise ValueError('expected positive dt, nonnegative max_force and ordered limits')

    axis = _math.rotate(local_axis, xquat[:, 0])
    arm = _math.rotate(local_anchor, xquat)
    reach = xpos[:, 1] - xpos[:, 0] + arm[:, 1]
    relative = _math.quat_mul(_math.quat_inv(xquat[:, 0]), xquat[:, 1])
    axial = _dot(relative[:, 1:], local_axis)
    cosine, sine = np.cos(reference / 2), np.sin(reference / 2)
    real = relative[:, 0] * cosine + axial * sine
    imag = axial * cosine - relative[:, 0] * sine
    angle = 2 * np.arctan2(np.where(real < 0, -imag, imag), np.abs(real))
    offset = np.where(hinge, np.where(real == 0, np.pi, angle), _dot(axis, reach - arm[:, 0]))
    origin = np.where(hinge, reference, 0)
    lower = valid & (offset <= limits[:, 0] - origin)
    upper = valid & (offset >= limits[:, 1] - origin)

    linear = np.where(hinge[:, None], 0, axis)
    start = np.where(hinge[:, None], axis, np.cross(reach, axis))
    end = np.where(hinge[:, None], axis, np.cross(arm[:, 1], axis))
    torque = np.stack((-start, end), axis=1)
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    speed = _dot(velocity[:, 1] - velocity[:, 0], linear) + _dot(omega, torque).sum(axis=1)
    response = inv_mass.sum(axis=1) * _dot(linear, linear) + _dot(torque, spin).sum(axis=1)
    solve = valid & (response > 0)
    budget = np.where(valid, max_force * dt, 0)
    previous = np.where(solve, impulse, 0)
    change = np.divide(target_speed - speed, response, out=np.zeros_like(speed), where=solve)
    total = np.clip(previous + change, np.where(lower, 0, -budget), np.where(upper, 0, budget))
    delta = total - previous
    work = delta * (speed + 0.5 * response * delta)
    push = linear * delta[:, None]
    move = inv_mass[..., None] * np.stack((-push, push), axis=1)
    turn = spin * delta[:, None, None]
    updated = np.where(move == 0, velocity, velocity + move)
    updated_spin = np.where(turn == 0, omega, omega + turn)
    return MotorResult(origin + offset, speed, np.stack((lower, upper), axis=1), response,
                       budget, total, delta, work, updated, updated_spin, ~solve)
