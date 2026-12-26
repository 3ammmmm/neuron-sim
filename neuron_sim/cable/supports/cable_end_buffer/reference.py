"""Axially guided cable endpoints with spring, damper and hard travel stops."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableEndBuffer(NamedTuple):
    displacement: np.ndarray
    speed: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    axial_force: np.ndarray
    stop_force: np.ndarray
    support_reaction: np.ndarray
    endpoint_force: np.ndarray
    limit: np.ndarray
    released: np.ndarray


def run(origin, axis, displacement, speed, cable_force, mass, stiffness, damping, lower, upper, dt) -> CableEndBuffer:
    """Advance independent endpoints, without modifying the input frame.

    cable_force is the tension vector pulling each endpoint (zero if slack),
    shape (nenv, ..., 3). Spring rest position origin and nonzero axis broadcast
    to this shape; scalar states and parameters broadcast to its leading axes.
    Displacement is distance along the normalized axis, speed its time derivative.

    Sample spring and damper at entry. Advance speed then displacement, arresting
    outward speed inelastically at either stop. stop_force is signed impulse/dt.
    support_reaction acts on the moving end (guide + spring + damper + stop);
    endpoint_force is the net load including cable pull. limit is -1/0/+1 for
    lower/free/upper at exit. released marks departure from either initial stop.
    """
    if cable_force.ndim < 2 or cable_force.shape[-1] != 3 or cable_force.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 cable force (nenv, ..., 3)')
    dtype = cable_force.dtype

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array)):
            raise ValueError('expected finite buffer inputs')
        return array

    origin = parameter(origin, cable_force.shape)
    length, direction = _normalize(parameter(axis, cable_force.shape))
    if np.any(length == 0) or not np.all(np.isfinite(length)) or not np.all(np.isfinite(cable_force)):
        raise ValueError('expected nonzero finite axis length and finite cable force')
    displacement, speed, mass, stiffness, damping, lower, upper, dt = (
        parameter(value, cable_force.shape[:-1])
        for value in (displacement, speed, mass, stiffness, damping, lower, upper, dt)
    )
    if np.any((mass <= 0) | (dt <= 0) | (stiffness < 0) | (damping < 0)):
        raise ValueError('expected positive mass and dt, nonnegative stiffness and damping')
    if np.any((lower >= upper) | (displacement < lower) | (displacement > upper)):
        raise ValueError('expected ordered stops and displacement within travel')

    axial_force = np.sum(cable_force * direction, axis=-1)
    restoring = -stiffness * displacement - damping * speed
    drive = axial_force + restoring
    trial_speed = speed + dt * drive / mass
    position_1d = np.clip(displacement + dt * trial_speed, lower, upper)
    at_lower = position_1d == lower
    at_upper = position_1d == upper
    stopped = (at_lower & (trial_speed < 0)) | (at_upper & (trial_speed > 0))
    next_speed = np.where(stopped, 0, trial_speed)
    net = np.where(stopped, -mass * speed / dt, drive)
    stop_force = net - drive
    endpoint_force = net[..., None] * direction
    limit = at_upper.astype(np.int8) - at_lower.astype(np.int8)
    released = ((displacement == lower) & ~at_lower) | ((displacement == upper) & ~at_upper)
    return CableEndBuffer(position_1d, next_speed, origin + position_1d[..., None] * direction,
                          next_speed[..., None] * direction, axial_force, stop_force,
                          endpoint_force - cable_force, endpoint_force, limit, released)
