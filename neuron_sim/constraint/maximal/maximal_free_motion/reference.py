"""Batched unconstrained rigid-body step in world coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class FreeMotionResult(NamedTuple):
    inertia: np.ndarray
    inv_inertia: np.ndarray
    inv_mass: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
        fixed=False, kinematic=False) -> FreeMotionResult:
    """Advance COM states by semi-implicit Euler, without changing inputs.

    Vectors are (nenv, nbody, 3) in world space, torque is about the COM,
    and unit wxyz xquat maps body to world. Mass, boolean fixed/kinematic
    masks and SPD body inertia broadcast to (nenv, nbody) with trailing
    (3, 3) for inertia. Gravity and dt broadcast to (nenv, 3) and (nenv,).

    World inertia and inverse response refer to the input pose. Fixed
    (including zero mass) and externally driven bodies keep their supplied
    pose and speeds and have zero inverse response, even with zero inertia.
    """
    dtype = xpos.dtype
    fields = (xquat, velocity, omega, mass, inertia, force, torque)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    nenv, nbody, width = xpos.shape
    batch = (nenv, nbody)
    if width != 3 or xquat.shape != batch + (4,) or any(
        field.shape != xpos.shape for field in (velocity, omega, force, torque)
    ):
        raise ValueError('expected three-vector body fields and wxyz quaternions')
    mass = np.broadcast_to(mass, batch)
    inertia = np.broadcast_to(inertia, batch + (3, 3))
    fixed = np.broadcast_to(fixed, batch)
    kinematic = np.broadcast_to(kinematic, batch)
    gravity = np.broadcast_to(np.asarray(gravity, dtype=dtype), (nenv, 3))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if fixed.dtype != np.bool_ or kinematic.dtype != np.bool_:
        raise ValueError('expected boolean body masks')
    if not np.all(mass >= 0) or not np.all(dt > 0):
        raise ValueError('expected nonnegative mass and positive dt')

    dynamic = (mass > 0) & ~fixed & ~kinematic
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=dynamic)
    rotation = _math.quat_to_mat(xquat)
    world = rotation @ inertia @ rotation.swapaxes(-1, -2)
    active = dynamic[..., None, None]
    identity = np.broadcast_to(np.eye(3, dtype=dtype), world.shape)
    lower, failed = _chol.factor(np.where(active, world, identity).reshape(-1, 3, 3))
    if np.any(failed):
        raise ValueError('expected positive definite dynamic inertia')
    inverse = _chol.solve(lower, identity.reshape(-1, 3, 3)).reshape(world.shape)
    inv_inertia = np.where(active, inverse, 0)

    momentum = (world @ omega[..., None])[..., 0]
    net = torque - np.cross(omega, momentum)
    alpha = (inv_inertia @ net[..., None])[..., 0]
    step = dt[:, None, None]
    linear = velocity + step * (gravity[:, None, :] + inv_mass[..., None] * force)
    spin = omega + step * alpha
    position = xpos + step * linear
    axis, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(axis, dt[:, None] * speed)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    mask = dynamic[..., None]
    return FreeMotionResult(world, inv_inertia, inv_mass, np.where(mask, linear, velocity),
                            np.where(mask, spin, omega), np.where(mask, position, xpos),
                            np.where(mask, orientation, xquat))
