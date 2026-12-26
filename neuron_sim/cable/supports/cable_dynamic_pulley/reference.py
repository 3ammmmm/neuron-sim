"""Two unilateral cable spans coupled by a pulley with rotational inertia."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableDynamicPulley(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    center: np.ndarray
    length: np.ndarray
    actual_change: np.ndarray
    angle: np.ndarray
    angular_velocity: np.ndarray
    tension: np.ndarray
    cable_torque: np.ndarray
    stop_torque: np.ndarray
    support_reaction: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


def _exchange(gap, mass, rim_mass, free):
    """Solve M(x-free) = m0[g0-x]+ - m1[g1+x]+ before travel limits.

    The residual increases strictly. Its signs at x=g0 and x=-g1 select
    the loaded sides, leaving a single linear equation for the root.
    """
    left, right = gap.T
    first, second = mass.T
    overlap = np.maximum(left + right, 0)
    active_left = rim_mass * (left - free) + second * overlap > 0
    active_right = rim_mass * (right + free) + first * overlap > 0
    first = first * active_left
    second = second * active_right
    return (rim_mass * free + first * left - second * right) / (rim_mass + first + second)


def run(position, velocity, inv_mass, center, center_velocity, length, radius, inertia,
        angle, angular_velocity, drive_torque, dt, min_length=0, max_length=None,
        external_force=0, guide_offset=0) -> CableDynamicPulley:
    """Advance one pulley per environment by a positive scalar dt.

    Endpoint states are (E, 2, 3); forces and fixed world-frame guide offsets
    broadcast to that shape. Guides translate with the prescribed (E, 3)
    center. Lengths, bounds and inverse masses broadcast to (E, 2), rotor
    data to (E,). Positive rotation pays out side 0 by r * delta_angle and
    takes up side 1. Feed back both lengths and all updated states.

    As in cable_winch, a zero inverse mass locks that endpoint and disables
    its span's tension. Support reaction is the force required to balance
    the cable load on the hub; reaction balances fixed endpoint loads.
    Stop torque acts on the rotor, including the step reaching a bound.
    """
    if position.ndim != 3 or position.shape[1:] != (2, 3) or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, 2, 3) endpoint states')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError('expected finite endpoint states')

    def values(data, shape):
        array = np.broadcast_to(np.asarray(data, dtype=dtype), shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite pulley inputs')
        return array

    dt = values(dt, ())
    radius, inertia, angle, angular_velocity, drive_torque = (
        values(data, position.shape[:1]) for data in (radius, inertia, angle, angular_velocity, drive_torque)
    )
    if dt <= 0 or np.any((radius <= 0) | (inertia <= 0)):
        raise ValueError('expected positive dt, radius and inertia')
    weights, length, lower = (values(data, position.shape[:2]) for data in (inv_mass, length, min_length))
    upper = np.full_like(length, np.inf) if max_length is None else values(max_length, length.shape)
    if np.any((weights < 0) | (lower < 0) | (length < lower) | (length > upper)):
        raise ValueError('expected nonnegative inverse masses and feasible length bounds')
    center_shape = (len(position), 3)
    center = values(center, center_shape) + dt * values(center_velocity, center_shape)
    guides = center[:, None] + values(guide_offset, position.shape)
    force = values(external_force, position.shape)
    fixed = weights == 0
    predicted = cable_node_step.run(position, velocity, force, weights, 0, dt, True, fixed).position
    distance, direction = _normalize(predicted - guides)
    mass = np.divide(1, weights, out=np.zeros_like(weights), where=~fixed)
    free = radius * dt * (angular_velocity + dt * drive_torque / inertia)
    trial = _exchange(distance - length, mass, inertia / (radius * radius), free)
    minimum = np.maximum(lower[:, 0] - length[:, 0], length[:, 1] - upper[:, 1])
    maximum = np.minimum(upper[:, 0] - length[:, 0], length[:, 1] - lower[:, 1])
    transfer = np.clip(trial, minimum, maximum)
    change = np.stack((transfer, -transfer), axis=1)
    available = np.clip(length + change, lower, upper)
    correction = np.where(fixed, 0, np.maximum(distance - available, 0))
    tension = mass * correction / (dt * dt)
    projected = predicted - correction[..., None] * direction
    recovered = (projected - position) / dt
    support = -(tension[..., None] * direction).sum(axis=1)
    reaction = np.where(fixed[..., None], -force, 0)
    rotation = transfer / radius
    omega = rotation / dt
    torque = radius * (tension[:, 0] - tension[:, 1])
    stop = np.where(transfer != trial, inertia * (omega - angular_velocity) / dt - drive_torque - torque, 0)
    return CableDynamicPulley(projected, recovered, center, available, change, angle + rotation,
                              omega, tension, torque, stop, support, reaction, fixed)
