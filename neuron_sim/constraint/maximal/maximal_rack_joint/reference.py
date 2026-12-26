"""Batched rack and pinion projection with two unilateral flanks."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class RackJointResult(NamedTuple):
    coordinate: np.ndarray
    speed: np.ndarray
    position_error: np.ndarray
    velocity_error: np.ndarray
    active: np.ndarray
    bias: np.ndarray
    effective_mass: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    residual: np.ndarray
    no_response: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id, local_axis,
        pitch, sign, reference, backlash, beta, dt, valid, angle=0, impulse=0) -> RackJointResult:
    """Constrain slide - sign * pitch * twist - reference to [-lower, upper].

    body_id (2, 2) lists hinge then slide, base then tip. Local unit axes
    (..., 2, 3) belong to the bases; local COM anchors (..., 2, 2, 3)
    use the same joint/end order. Body states are (env, body, ...), unit
    wxyz poses, world velocities and world inverse inertia. Scalars broadcast
    to (env,), backlash and impulse to (env, 2) in lower, upper order.

    Pitch is distance per radian. Pass the last coordinate[:, 0] as angle
    to select the nearest turn. Coordinates and errors precede projection.
    Active seeds are already in input speeds; stale seeds are dropped.
    Residual is the updated signed row speed minus the signed bias target.
    Drift dynamic bodies with corrected velocities, without external forces.
    Unsolvable environments and fixed poses do not advance.
    """
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    pairs = np.asarray(body_id)
    if pairs.shape != (2, 2) or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('expected two pairs of integer body indices')
    if np.any((pairs < 0) | (pairs >= xpos.shape[1])) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('expected distinct in-range bodies per joint')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    pitch, sign, reference, beta, dt, angle = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                                               for value in (pitch, sign, reference, beta, dt, angle))
    clearance, seed = (np.broadcast_to(np.asarray(value, dtype=dtype), batch + (2,))
                       for value in (backlash, impulse))
    if np.any(valid & ((dt <= 0) | (pitch <= 0) | (abs(sign) != 1) | (clearance < 0).any(axis=1))):
        raise ValueError('expected positive dt and pitch, unit sign and nonnegative backlash')

    (shaft, wheel), (guide, rack) = pairs
    axes = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (2, 3))
    hinge = axes[:, 0]
    relative = _math.quat_mul(_math.quat_inv(xquat[:, shaft]), xquat[:, wheel])
    real, axial = relative[:, 0], _dot(relative[:, 1:], hinge)
    norm = real**2 + axial**2
    principal = 2 * np.arctan2(np.where(real < 0, -axial, axial), abs(real))
    principal = np.where(real == 0, np.pi, principal)
    turn = 2 * np.pi
    twist = np.where(norm > 0, principal + turn * np.rint((angle - principal) / turn), angle)
    total = _math.rotate(hinge, xquat[:, shaft]) + _math.rotate(hinge, xquat[:, wheel])
    tangent = np.divide(total, 2 * norm[:, None], out=np.zeros_like(total), where=norm[:, None] > 0)
    angular_speed = _dot(tangent, omega[:, wheel] - omega[:, shaft])

    axis = _math.rotate(axes[:, 1], xquat[:, guide])
    anchors = np.broadcast_to(np.asarray(local_anchor, dtype=dtype), batch + (2, 2, 3))
    arms = _math.rotate(anchors[:, 1], xquat[:, pairs[1]])
    reach = xpos[:, rack] - xpos[:, guide] + arms[:, 1]
    slide = _dot(axis, reach - arms[:, 0])
    start, end = np.cross(reach, axis), np.cross(arms[:, 1], axis)
    slide_speed = (_dot(axis, velocity[:, rack] - velocity[:, guide])
                   + _dot(end, omega[:, rack]) - _dot(start, omega[:, guide]))
    ratio = sign * pitch
    error = slide - ratio * twist - reference
    rate = slide_speed - ratio * angular_speed

    force, torque = np.zeros_like(velocity), np.zeros_like(omega)
    force[:, guide], force[:, rack] = -axis, axis
    torque[:, guide], torque[:, rack] = -start, end
    torque[:, shaft] += ratio[:, None] * tangent
    torque[:, wheel] -= ratio[:, None] * tangent
    move = inv_mass[..., None] * force
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    response = (_dot(force, move) + _dot(torque, spin)).sum(axis=1)
    defined = valid & (norm > 0)
    solve = defined & (response > 0)
    mass = np.divide(1, response, out=np.zeros_like(response), where=solve)
    depth = np.stack((-error, error), axis=1) - clearance
    active = defined[:, None] & (depth >= 0)
    gain = np.divide(beta, dt, out=np.zeros_like(dt), where=defined)
    bias = np.where(active, depth * gain[:, None], 0)
    accumulated = np.zeros_like(seed)
    delta = np.zeros_like(rate)
    for side, direction in enumerate((1, -1)):
        enabled = active[:, side] & solve
        old = np.where(enabled, seed[:, side], 0)
        inward = direction * (rate + response * delta)
        trial = old + mass * (bias[:, side] - inward)
        accumulated[:, side] = np.where(enabled, np.maximum(0, trial), 0)
        delta += direction * (accumulated[:, side] - old)

    scale = delta[:, None, None]
    linear = np.where((scale != 0) & (move != 0), velocity + scale * move, velocity)
    angular = np.where((scale != 0) & (spin != 0), omega + scale * spin, omega)
    residual = (_dot(force, linear) + _dot(torque, angular)).sum(axis=1) - bias[:, 0] + bias[:, 1]
    dynamic = solve[:, None] & ((inv_mass > 0) | (inv_inertia != 0).any(axis=(-2, -1)))
    step = np.where(dynamic, dt[:, None], 0)
    direction, speed = _math.normalize_with_norm(angular)
    rotation = _math.axis_angle_to_quat(direction, step * speed)
    orientation = _math.normalize(_math.quat_mul(rotation, xquat))
    return RackJointResult(np.stack((twist, slide), axis=1), np.stack((angular_speed, slide_speed), axis=1),
                           error, rate, active, bias, mass, accumulated, linear, angular, residual, ~solve,
                           np.where(dynamic[..., None], xpos + step[..., None] * linear, xpos),
                           np.where(dynamic[..., None], orientation, xquat))
