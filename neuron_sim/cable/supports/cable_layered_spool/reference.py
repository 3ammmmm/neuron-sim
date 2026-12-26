"""Close-packed circular cable turns on a finite cylindrical drum."""

from typing import NamedTuple

import numpy as np


class CableLayeredSpool(NamedTuple):
    angle: np.ndarray
    angular_velocity: np.ndarray
    layer: np.ndarray
    progress: np.ndarray
    radius: np.ndarray
    wound_length: np.ndarray
    actual_change: np.ndarray
    load_torque: np.ndarray


def run(angle, angular_velocity, drive_torque, tension, core_radius, width, diameter,
        layers, inertia, dt) -> CableLayeredSpool:
    """Step independent drums; all inputs broadcast to angle.shape (nenv, ...).

    Angle (radians from empty) and drive torque are positive for winding.
    Tension acts at the entry radius, opposing winding. Semi-implicit Euler
    stops outward motion at either limit. Return end geometry and inventory;
    actual_change is available cable gained by payout, as in cable_winch.
    Each layer fits floor(width / diameter) turns. At an internal seam use
    the next zero-based layer at progress 0; full ends the last layer at 1.
    """
    angle = np.asarray(angle)
    dtype = angle.dtype
    if not angle.ndim or dtype not in (np.float32, np.float64):
        raise ValueError('expected batched float32 or float64 angle')
    values = tuple(np.broadcast_to(np.asarray(value, dtype=dtype), angle.shape) for value in (
        angular_velocity, drive_torque, tension, core_radius, width, diameter, layers, inertia, dt))
    speed, drive, tension, core, width, diameter, layers, inertia, dt = values
    if not all(np.isfinite(value).all() for value in (angle, *values)):
        raise ValueError('expected finite inputs')
    if np.any((core <= 0) | (diameter <= 0) | (width < diameter) | (layers < 1) | (layers != np.floor(layers))):
        raise ValueError('expected positive drum dimensions, whole layers and at least one turn per layer')
    if np.any((inertia <= 0) | (dt < 0) | (tension < 0)):
        raise ValueError('expected positive inertia and nonnegative timestep and tension')

    span = np.floor(width / diameter) * (2 * np.pi)
    capacity = layers * span
    if np.any((angle < 0) | (angle > capacity)):
        raise ValueError('angle outside drum capacity')

    def geometry(position):
        index = np.floor(position / span)
        index = np.where(position < index * span, index - 1, index)
        index = np.where(position >= (index + 1) * span, index + 1, index)
        index = np.minimum(index, layers - 1)
        radius = core + (index + 0.5) * diameter
        return index, radius

    initial, arm = geometry(angle)
    load = -tension * arm
    speed = speed + dt * (drive + load) / inertia
    end = np.clip(angle + dt * speed, 0, capacity)
    stopped = ((end == 0) & (speed < 0)) | ((end == capacity) & (speed > 0))
    speed = np.where(stopped & (dt > 0), 0, speed)
    layer, radius = geometry(end)
    offset = np.where(end == capacity, span, end - layer * span)
    wound = layer * span * (core + 0.5 * layer * diameter) + offset * radius

    lower = np.minimum(initial, layer)
    upper = np.maximum(initial, layer)
    first = ((lower + 1) * span - np.minimum(angle, end)) * np.minimum(arm, radius)
    last = (np.maximum(angle, end) - upper * span) * np.maximum(arm, radius)
    middle = (upper - lower - 1) * span * (arm + radius) * 0.5
    travel = np.where(initial == layer, (angle - end) * arm, np.copysign(first + middle + last, angle - end))
    return CableLayeredSpool(end, speed, layer.astype(np.int64), offset / span, radius, wound, travel, load)
