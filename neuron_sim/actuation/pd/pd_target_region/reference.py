"""Implicit normal feedback towards a closed ellipsoid."""

from typing import NamedTuple

import numpy as np


class RegionResult(NamedTuple):
    closest: np.ndarray
    normal: np.ndarray
    distance: np.ndarray
    outside: np.ndarray
    feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    xpos: np.ndarray


def _project(position, center, rotation, axes):
    """Solve sum((a*y/(a²+lambda))²) = 1 in principal coordinates."""
    local = (rotation.swapaxes(1, 2) @ (position - center)[..., None])[..., 0]
    outside = np.sum((local / axes) ** 2, axis=1) > 1
    squared = axes * axes
    product = axes * local
    upper = np.sqrt(np.sum(product * product, axis=1, keepdims=True))
    lower = np.zeros_like(upper)
    for _ in range(32 if position.dtype == np.float32 else 64):
        middle = (lower + upper) * 0.5
        beyond = np.sum((product / (squared + middle)) ** 2, axis=1, keepdims=True) > 1
        lower = np.where(beyond, middle, lower)
        upper = np.where(beyond, upper, middle)

    gradient = local / (squared + upper)
    length = np.sqrt(np.sum(gradient * gradient, axis=1, keepdims=True))
    unit = gradient / np.where(outside[:, None], length, 1)
    normal = np.where(outside[:, None], (rotation @ unit[..., None])[..., 0], 0)
    closest = center + (rotation @ (squared * gradient)[..., None])[..., 0]
    distance = np.where(outside, (upper * length)[:, 0], 0)
    return np.where(outside[:, None], closest, position), normal, distance, outside


def step(xpos, jacp, qvel, mass_response, center, rotation, semiaxes, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf) -> RegionResult:
    """Freeze the world Jacobian and outward normal for one step.

    mass_response is PSD inverse mass (nenv, nv, nv), jacp is J.T
    (nenv, nv, 3). Columns of rotation are orthonormal world axes.
    Geometry, scalar gains/dt and per-DOF bounds broadcast over environments.
    Inside (including the boundary), closest is xpos and normal is zero.

    Outside, inward magnitude = kp [distance + dt v_end]+ + kd [v_end]+,
    where v_end is signed outward speed before generalized force clipping.
    Clip once, then compute all end states from the submitted force.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a square float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]

    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))

    position, axes = batch(xpos, 3), batch(semiaxes, 3)
    jac, initial = batch(jacp, nv, 3), batch(qvel, nv)
    spring, damping, dt = map(batch, (kp, kd, timestep))
    lower, upper = batch(force_min, nv), batch(force_max, nv)
    if not np.all(np.isfinite(axes) & (axes > 0)):
        raise ValueError("Expected finite positive semiaxes")
    if not np.all((spring >= 0) & (damping >= 0) & (dt > 0)) or not np.all(lower <= upper):
        raise ValueError("Expected nonnegative gains, positive timestep and ordered limits")

    closest, normal, distance, outside = _project(position, batch(center, 3), batch(rotation, 3, 3), axes)
    direction = (jac @ normal[..., None])[..., 0]
    speed = np.sum(direction * initial, axis=1)
    mobility = np.sum(direction * (mass @ direction[..., None])[..., 0], axis=1)
    bias = spring * distance
    outward = speed > dt * mobility * bias
    slope = dt * spring + np.where(outward, damping, 0)
    magnitude = np.maximum(bias + slope * speed, 0) / (1 + dt * mobility * slope)
    feedback = np.where(outside & (mobility > 0), -magnitude, 0)
    raw = direction * feedback[:, None]
    submitted = np.where((feedback[:, None] != 0) & (direction != 0), np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    end = initial + dt[:, None] * qacc
    velocity = (jac.swapaxes(1, 2) @ end[..., None])[..., 0]
    return RegionResult(closest, normal, distance, outside, feedback, raw, submitted, qacc,
                        end, velocity, position + dt[:, None] * velocity)
