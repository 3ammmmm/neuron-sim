"""World angular momentum and material rotation of cable sections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class CableSectionMotion(NamedTuple):
    world_inertia: np.ndarray
    angular_momentum: np.ndarray
    gyro: np.ndarray
    edge_torque: np.ndarray
    reaction_torque: np.ndarray
    total_reaction: np.ndarray
    next_angular_momentum: np.ndarray
    next_omega: np.ndarray
    next_quat: np.ndarray


def _tensor(rotation, diagonal):
    return (rotation * diagonal[..., None, :]) @ rotation.swapaxes(-1, -2)


def _apply(tensor, vector):
    return (tensor @ vector[..., None])[..., 0]


def run(quat, omega, inertia, dt, endpoint_torque=0, offset=0, force=0, fixed=False) -> CableSectionMotion:
    """Advance independent sections; quat (nenv, nedge, 4) maps material to world (wxyz).

    Principal moments and world angular velocity broadcast to (nenv, nedge, 3).
    World endpoint couples, center-to-load arms and forces broadcast to
    (nenv, nedge, 2, 3), in start/end order, signed as acting on the section.
    dt and fixed broadcast to (nenv, nedge). Fixed states are frozen; reaction
    is the opposing couple on each fixed section, summed per environment.

    Predict world spin by Euler's equation for the exponential rotation,
    then recover spin from the updated momentum in the new frame.
    """
    dtype = quat.dtype
    if quat.ndim != 3 or quat.shape[-1] != 4 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 quat of shape (nenv, nedge, 4)')
    shape = quat.shape[:2]

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, *tail))

    omega = field(omega, 3)
    inertia = field(inertia, 3)
    dt = field(dt)
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    if not np.all(np.isfinite(inertia) & (inertia > 0)):
        raise ValueError('expected finite positive principal moments')
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative timestep')
    length = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected nonzero finite quaternion norm')
    unit = quat / length
    rotation = _math.quat_to_mat(unit)
    world = _tensor(rotation, inertia)
    momentum = _apply(world, omega)
    gyro = np.cross(omega, momentum)
    eccentric = np.cross(field(offset, 2, 3), field(force, 2, 3))
    torque = (field(endpoint_torque, 2, 3) + eccentric).sum(axis=2)
    reaction = np.where(fixed[..., None], -torque, 0)

    active = (~fixed & (dt != 0))[..., None]
    step = dt[..., None]
    next_momentum = np.where(active, momentum + step * torque, momentum)
    prediction = omega + step * _apply(_tensor(rotation, 1 / inertia), torque - gyro)
    local_spin = _apply(rotation.swapaxes(-1, -2), prediction)
    advanced = _math.normalize(_math.quat_integrate(unit, local_spin, dt))
    inverse = _tensor(_math.quat_to_mat(advanced), 1 / inertia)
    next_omega = np.where(active, _apply(inverse, next_momentum), omega)
    next_quat = np.where(active, advanced, quat)
    return CableSectionMotion(world, momentum, gyro, torque, reaction, reaction.sum(axis=1),
                              next_momentum, next_omega, next_quat)
