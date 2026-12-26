"""Implicit distance springs on a batch of maximal-coordinate body graphs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_sweep.reference import maximal_loop_sweep
from neuron_sim.primitives.vector_math import reference as _math


class DistanceResult(NamedTuple):
    arm: np.ndarray
    anchors: np.ndarray
    distance: np.ndarray
    error: np.ndarray
    axis: np.ndarray
    relative_velocity: np.ndarray
    effective_mass: np.ndarray
    no_response: np.ndarray
    impulse: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id,
        target, dt, target_speed=0, compliance=0, damping=0, valid=True, iterations=1) -> DistanceResult:
    """Sweep bilateral links in row order, then drift once with the updated twists.

    World COM vectors (E,B,3), unit body-to-world wxyz (E,B,4), world PSD
    inverse inertia (E,B,3,3) and inverse mass (E,B) describe the free state.
    Zero inverse mass AND inertia prescribe both pose and twist. body_id (R,2)
    indexes distinct bodies. Local COM offsets broadcast to (E,R,2,3), dt to
    (E,), and all other row parameters to (E,R). Inputs are not modified.

    Initial speed is Jv along axis 0->1. For step h, compliance a, damping d,
    error C = distance - target and u = Jv_new - target_speed, solve
    a*p/h + C + (h + a*d)*u = 0, including the rigid limit a=0.
    Effective mass excludes softness. Disabled, coincident and zero-response
    rows have zero mass and impulse. Positive p pushes ends apart. World
    forces and COM torques are per row and end, including prescribed ends.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body and anchor arrays')
    nenv, nbody, width = xpos.shape
    batch = (nenv, nbody)
    if (width != 3 or velocity.shape != xpos.shape or omega.shape != xpos.shape or xquat.shape != batch + (4,)
            or inv_mass.shape != batch or inv_inertia.shape != batch + (3, 3)):
        raise ValueError('inconsistent body fields')
    body_id = np.asarray(body_id)
    if (body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer)
            or np.any((body_id < 0) | (body_id >= nbody))):
        raise ValueError('expected two in-range body indices per row')
    rows = (nenv, len(body_id))
    local_anchor = np.broadcast_to(local_anchor, rows + (2, 3))
    valid = np.broadcast_to(valid, rows)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None]
    target, target_speed, compliance, damping = (
        np.broadcast_to(np.asarray(value, dtype=dtype), rows) for value in (target, target_speed, compliance, damping)
    )
    if valid.dtype != np.bool_ or not np.all(dt > 0) or np.any(inv_mass < 0):
        raise ValueError('expected boolean valid, positive dt and nonnegative inverse mass')
    if np.any((target < 0) | (compliance < 0) | (damping < 0)):
        raise ValueError('expected nonnegative target length, compliance and damping')

    arm = _math.rotate(local_anchor, xquat[:, body_id])
    anchors = xpos[:, body_id] + arm
    gap = anchors[:, :, 1] - anchors[:, :, 0]
    distance = _math.norm(gap)
    axis = np.divide(gap, distance[..., None], out=np.zeros_like(gap), where=distance[..., None] > 0)
    error = distance - target
    linear = np.stack((-axis, axis), axis=2)
    angular = np.cross(arm, linear)
    jac = np.concatenate((linear, angular), axis=-1)
    twist = np.concatenate((velocity, omega), axis=-1)
    speed = np.sum(jac * twist[:, body_id], axis=(2, 3))
    rotation = (inv_inertia[:, body_id] @ angular[..., None])[..., 0]
    response = np.sum(inv_mass[:, body_id] * np.sum(linear * linear, axis=-1)
                      + np.sum(angular * rotation, axis=-1), axis=2)
    active = valid & (distance > 0) & (response > 0)
    mass = np.divide(1, response, out=np.zeros_like(response), where=active)

    timescale = dt + compliance * damping
    bias = error / timescale - target_speed
    softness = compliance / (dt * timescale)
    impulse, updated, _ = maximal_loop_sweep(inv_mass, inv_inertia, twist, body_id, jac, bias,
                                            softness, active, iterations)
    reaction = np.where(active[..., None, None], jac * (impulse / dt)[..., None, None], 0)
    moving = ((inv_mass > 0) | inv_inertia.any(axis=(-2, -1)))[..., None]
    updated = np.where(moving & (updated != twist), updated, twist)
    velocity, omega = updated[..., :3], updated[..., 3:]
    position = xpos + dt[..., None] * velocity
    spin_axis, speed_norm = _math.normalize_with_norm(omega)
    delta = _math.axis_angle_to_quat(spin_axis, dt * speed_norm)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    return DistanceResult(arm, anchors, distance, error, axis, speed, mass, ~active, impulse,
                          reaction[..., :3], reaction[..., 3:], velocity, omega,
                          np.where(moving, position, xpos), np.where(moving, orientation, xquat))
