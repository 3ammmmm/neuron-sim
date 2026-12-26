"""Batched unilateral limits on one free maximal-coordinate joint axis."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class JointLimitResult(NamedTuple):
    coordinate: np.ndarray
    speed: np.ndarray
    active: np.ndarray
    bias: np.ndarray
    effective_mass: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
        limits, reference, beta, dt, valid, impulse=0) -> JointLimitResult:
    """Project lower then upper, without integrating poses or modifying inputs.

    Body vectors (nenv, 2, 3) refer to the COM. Unit xquat is wxyz. Anchors
    are local; speeds and inverse inertia are world-space. local_axis is a
    unit direction in body 0. Slide measures anchor separation along this
    rotating axis. Hinge assumes aligned joint frames at zero and measures
    relative twist nearest reference (radians), with axial angular speed.
    hinge and valid are boolean; all scalar parameters broadcast to (nenv,).

    limits, active, bias, effective_mass and impulse use (nenv, 2), lower
    first. Active includes equality. Positive bias requests inward speed.
    Active seeds must already be reflected in incoming speeds; only changes
    are applied. Stale seeds on inactive rows are discarded without recoil.
    Disabled or immovable pairs have zero mass and impulses on both rows.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    hinge = np.broadcast_to(hinge, batch)
    valid = np.broadcast_to(valid, batch)
    local_axis = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (3,))
    limits = np.broadcast_to(np.asarray(limits, dtype=dtype), batch + (2,))
    seed = np.broadcast_to(np.asarray(impulse, dtype=dtype), limits.shape)
    reference, beta, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), batch) for value in (reference, beta, dt))
    if hinge.dtype != np.bool_ or valid.dtype != np.bool_:
        raise ValueError('expected boolean hinge and valid')
    if np.any(valid & ((dt <= 0) | (limits[:, 0] > limits[:, 1]))):
        raise ValueError('expected positive dt and ordered limits')

    axis = _math.rotate(local_axis, xquat[:, 0])
    arm = _math.rotate(local_anchor, xquat)
    separation = (xpos[:, 1] - xpos[:, 0]) + (arm[:, 1] - arm[:, 0])
    relative = _math.quat_mul(_math.quat_inv(xquat[:, 0]), xquat[:, 1])
    axial = _dot(relative[:, 1:], local_axis)
    cosine, sine = np.cos(reference / 2), np.sin(reference / 2)
    real = relative[:, 0] * cosine + axial * sine
    imag = axial * cosine - relative[:, 0] * sine
    offset = 2 * np.arctan2(np.where(real < 0, -imag, imag), np.abs(real))
    offset = np.where(real == 0, np.pi, offset)
    origin = np.where(hinge, reference, 0)
    displacement = np.where(hinge, offset, _dot(axis, separation))
    coordinate = origin + displacement

    linear = np.where(hinge[:, None], 0, axis)
    angular0 = np.where(hinge[:, None], axis, np.cross(arm[:, 0] + separation, axis))
    angular1 = np.where(hinge[:, None], axis, np.cross(arm[:, 1], axis))
    angular = np.stack((-angular0, angular1), axis=1)
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, angular)
    speed = _dot(velocity[:, 1] - velocity[:, 0], linear) + _dot(omega, angular).sum(axis=1)
    response = inv_mass.sum(axis=1) * _dot(linear, linear) + _dot(angular, spin).sum(axis=1)
    no_response = ~valid | (response <= 0)

    bounds = limits - origin[:, None]
    gap = np.stack((displacement - bounds[:, 0], bounds[:, 1] - displacement), axis=1)
    active = valid[:, None] & (gap <= 0)
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=valid)
    bias = np.where(active, -gap, 0) * gain[:, None]
    solve = active & ~no_response[:, None]
    mass = np.divide(1, response[:, None], out=np.zeros_like(gap), where=solve)
    previous = np.where(solve, seed, 0)
    accumulated = np.zeros_like(gap)
    delta = np.zeros_like(speed)
    for row, direction in enumerate((1, -1)):
        inward = direction * (speed + response * delta)
        accumulated[:, row] = np.maximum(0, previous[:, row] + mass[:, row] * (bias[:, row] - inward))
        delta += direction * (accumulated[:, row] - previous[:, row])

    push = linear * delta[:, None]
    updated = velocity + inv_mass[..., None] * np.stack((-push, push), axis=1)
    return JointLimitResult(coordinate, speed, active, bias, mass, accumulated, updated,
                            omega + spin * delta[:, None, None], no_response)
