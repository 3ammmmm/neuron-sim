"""Two unilateral implicit stops on the distance between rigid body anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class ClearanceResult(NamedTuple):
    anchors: np.ndarray
    axis: np.ndarray
    distance: np.ndarray
    speed: np.ndarray
    gap: np.ndarray
    active: np.ndarray
    effective_mass: np.ndarray
    no_response: np.ndarray
    impulse: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
        compliance=0, damping=0, valid=True) -> ClearanceResult:
    """Advance one pair per environment from free world COM twists.

    Vectors are (E,2,3), unit body-to-world quaternions wxyz, inverse inertia
    in world coordinates. Zero inverse mass and inertia prescribe an end.
    Local COM offsets broadcast to (E,2,3); limits, compliance and damping
    to (E,2) in lower/upper order; dt and boolean valid to (E,).

    Gaps are positive inside. At or beyond a stop, solve for nonnegative
    inward impulse p: a*p/h + gap + (h+a*d)*gap_speed_new >= 0, with
    equality under load (compliance a, damping d, step h). The returned
    impulse is signed along 0->1 on end 1. Forces and COM moments include
    prescribed ends. Geometry and speed are sampled before the step.
    """
    dtype = xpos.dtype
    batch = (len(xpos), 2)
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    ):
        raise ValueError('expected matching float32 or float64 inputs')
    if (xpos.shape != batch + (3,) or velocity.shape != xpos.shape or omega.shape != xpos.shape
            or xquat.shape != batch + (4,) or inv_mass.shape != batch or inv_inertia.shape != batch + (3, 3)):
        raise ValueError('expected two bodies per environment')
    local_anchor = np.broadcast_to(local_anchor, xpos.shape)
    limits, compliance, damping = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                                   for value in (limits, compliance, damping))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch[:1])
    valid = np.broadcast_to(valid, batch[:1])
    if valid.dtype != np.bool_ or not np.all(dt > 0) or not np.all(inv_mass >= 0):
        raise ValueError('expected boolean valid, positive dt and nonnegative inverse mass')
    if not np.all((limits[:, 0] >= 0) & (limits[:, 0] <= limits[:, 1])):
        raise ValueError('expected ordered nonnegative distances')
    if not np.all((compliance >= 0) & (damping >= 0)):
        raise ValueError('expected nonnegative compliance and damping')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    delta = anchors[:, 1] - anchors[:, 0]
    distance = _math.norm(delta)
    axis = np.divide(delta, distance[:, None], out=np.zeros_like(delta), where=distance[:, None] > 0)
    points = velocity + np.cross(omega, arm)
    speed = np.sum(axis * (points[:, 1] - points[:, 0]), axis=-1)
    linear = np.stack((-axis, axis), axis=1)
    angular = np.cross(arm, linear)
    spin = (inv_inertia @ angular[..., None])[..., 0]
    response = inv_mass.sum(axis=1) + np.sum(angular * spin, axis=(1, 2))
    direction = np.array([1, -1], dtype=dtype)
    gap = direction * (distance[:, None] - limits)
    active = (gap <= 0) & (valid & (distance > 0) & (response > 0))[:, None]
    responsive = active.any(axis=1)
    mass = np.divide(1, response, out=np.zeros_like(response), where=responsive)
    step = dt[:, None]
    scale = step + compliance * damping
    drive = -gap - scale * direction * speed[:, None]
    denominator = compliance / step + scale * response[:, None]
    load = np.divide(drive, denominator, out=np.zeros_like(gap), where=active & (drive > 0))
    impulse = load[:, 0] - load[:, 1]

    push = impulse[:, None, None]
    force = np.where(push != 0, linear * (push / step[..., None]), 0)
    torque = np.where(push != 0, np.cross(arm, force), 0)
    moving = ((inv_mass > 0) | inv_inertia.any(axis=(-2, -1)))[..., None]
    loaded = moving & (push != 0)
    velocity = np.where(loaded, velocity + inv_mass[..., None] * linear * push, velocity)
    omega = np.where(loaded, omega + spin * push, omega)
    position = xpos + step[..., None] * velocity
    spin_axis, rate = _math.normalize_with_norm(omega)
    rotation = _math.axis_angle_to_quat(spin_axis, step * rate)
    orientation = _math.normalize(_math.quat_mul(rotation, xquat))
    return ClearanceResult(anchors, axis, distance, speed, gap, active, mass, ~responsive, impulse,
                           force, torque, velocity, omega, np.where(moving, position, xpos),
                           np.where(moving, orientation, xquat))
