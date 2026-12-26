"""Rigid-body fictitious loads in translating and rotating environments."""

from typing import NamedTuple

import numpy as np


class NoninertialFrameLoad(NamedTuple):
    translation: np.ndarray
    centrifugal: np.ndarray
    coriolis: np.ndarray
    euler: np.ndarray
    force: np.ndarray
    moment: np.ndarray


def noninertial_frame_load(
    position, velocity, body_mass, body_inertia, acceleration, omega, alpha, *,
    angular_velocity=None, moment_origin=None, selected=True, frame_to_world=None,
) -> NoninertialFrameLoad:
    """Return loads to apply, not the accelerations needed to carry the bodies.

    All inputs use moving-frame axes. position and velocity (E,B,3) are
    COM coordinates relative to the frame origin and their time derivative.
    angular_velocity is body spin relative to the frame (default zero).
    Mass, full COM inertia and boolean membership broadcast to (E,B),
    (E,B,3,3) and (E,B). Frame origin acceleration, omega and alpha are
    (E,3) or shared (3,). moment_origin defaults to the frame origin;
    supply (3,), (E,3) or (E,B,3) for other points.

    Each contribution is (E,B,6), force first, then moment about the given
    point. Totals are (E,B,3). Optional (E,3,3) or shared frame_to_world
    rotates all outputs into world axes without changing their physical sign.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected position and velocity (env, body, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('position and velocity must share a float32 or float64 dtype')
    batch = position.shape[:2]
    selected = np.broadcast_to(selected, batch)
    if selected.dtype != np.bool_:
        raise TypeError('selected must be boolean')
    member = selected[..., None]

    def frame_vector(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (batch[0], 3))[:, None, :]

    def body_vector(value):
        return np.where(member, np.broadcast_to(np.asarray(value, dtype=dtype), position.shape), 0)

    radius = body_vector(position)
    speed = body_vector(velocity)
    mass = np.where(selected, np.broadcast_to(np.asarray(body_mass, dtype=dtype), batch), 0)[..., None]
    tensor = np.broadcast_to(np.asarray(body_inertia, dtype=dtype), (*batch, 3, 3))
    inertia = np.where(member[..., None], tensor, 0)
    angular = frame_vector(omega)
    derivative = frame_vector(alpha)
    arm = radius
    if moment_origin is not None:
        point = frame_vector(moment_origin) if np.ndim(moment_origin) < 3 else body_vector(moment_origin)
        arm = radius - point
    if frame_to_world is not None:
        rotation = np.broadcast_to(np.asarray(frame_to_world, dtype=dtype), (batch[0], 3, 3))[:, None]

    def wrench(force, couple=0):
        moment = np.cross(arm, force) + couple
        if frame_to_world is not None:
            force = (rotation @ force[..., None])[..., 0]
            moment = (rotation @ moment[..., None])[..., 0]
        return np.concatenate((force, moment), axis=-1)

    momentum = (inertia @ angular[..., None])[..., 0]
    spin_couple = 0
    if angular_velocity is not None:
        second_moment_omega = 0.5 * np.trace(inertia, axis1=-2, axis2=-1)[..., None] * angular - momentum
        spin_couple = 2 * np.cross(body_vector(angular_velocity), second_moment_omega)
    translation = wrench(-mass * frame_vector(acceleration))
    centrifugal = wrench(-mass * np.cross(angular, np.cross(angular, radius)), -np.cross(angular, momentum))
    coriolis = wrench(-2 * mass * np.cross(angular, speed), spin_couple)
    euler = wrench(-mass * np.cross(derivative, radius), -(inertia @ derivative[..., None])[..., 0])
    total = translation + centrifugal + coriolis + euler
    return NoninertialFrameLoad(translation, centrifugal, coriolis, euler, total[..., :3], total[..., 3:])
