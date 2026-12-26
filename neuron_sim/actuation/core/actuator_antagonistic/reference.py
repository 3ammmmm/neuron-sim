"""Implicit response of two tension-only drives sharing a joint system."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class DriveResult(NamedTuple):
    tension: np.ndarray
    active: np.ndarray
    qfrc_actuator: np.ndarray
    delta_qvel: np.ndarray


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _bounds(response, demand, limit):
    """Test each endpoint with the opposite branch in conditional equilibrium.

    After eliminating joint velocity, each row reads
    T_i = clip(offset_i - slope_i * T_other, 0, limit_i).
    The product of the slopes is less than one (positive inertia and
    nonnegative damping), so each reduced scalar residual is increasing.
    """
    diagonal = 1 + response.diagonal(axis1=1, axis2=2)
    offset = demand / diagonal
    slope = response[:, (0, 1), (1, 0)] / diagonal
    at_zero = np.clip(offset, 0, limit)[:, ::-1]
    slack = offset <= slope * at_zero
    finite = np.isfinite(limit)
    endpoint = np.where(finite, limit, 0)
    at_limit = np.clip(offset - slope * endpoint[:, ::-1], 0, limit)[:, ::-1]
    capped = finite & (offset - slope * at_limit >= endpoint)
    return slack | capped, np.where(capped, endpoint, 0)


def step(inertia, actuator_moment, actuator_length, actuator_velocity, rest_length, kp, kd,
         preload, differential, timestep, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Return branch tensions, taut bits, drive torque and joint velocity change.

    M is SPD (nenv, nv, nv), J = dlength/dq is (nenv, 2, nv). Positive
    tension pulls, so qfrc_actuator = -J.T @ tension. Preload, differential
    (both in force units) and timestep are scalar or per environment.
    Branch parameters broadcast to (nenv, 2), applied force to (nenv, nv).

    At end speed v = actuator_velocity + J @ delta_qvel, tension is
    preload +/- differential + kp*(length + timestep*v - rest_length) + kd*v
    clipped to [0, force_max]. Disabled branches exert zero. Positive
    saturated tensions are active. Only delta_qvel includes external load.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('Expected a symmetric inertia batch')
    factor, failed = _chol.factor(inertia)
    if failed.any() or not np.isfinite(inertia).all():
        raise ValueError('Expected finite positive definite inertia')
    nenv, nv = inertia.shape[:2]
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.shape != (nenv, 2, nv):
        raise ValueError('Expected actuator_moment of shape (nenv, 2, nv)')

    def column(value):
        value = np.asarray(value, dtype=dtype)
        return np.broadcast_to(value[:, None] if value.ndim == 1 else value, (nenv, 1))

    preload, differential, timestep = map(column, (preload, differential, timestep))
    applied = np.broadcast_to(np.asarray(qfrc_applied, dtype=dtype), (nenv, nv))
    enabled = np.broadcast_to(enabled, (nenv, 2))
    moment = np.where(enabled[..., None], moment, 0)
    length, velocity, rest, kp, kd, limit = (
        np.where(enabled, np.broadcast_to(np.asarray(value, dtype=dtype), enabled.shape), 0)
        for value in (actuator_length, actuator_velocity, rest_length, kp, kd, force_max)
    )
    if not all(np.isfinite(value).all() for value in (
            timestep, preload, differential, applied, moment, length, velocity, rest, kp, kd)):
        raise ValueError('Expected finite inputs on enabled branches')
    if np.any(timestep <= 0) or np.any(kp < 0) or np.any(kd < 0) or not np.all(limit >= 0):
        raise ValueError('Expected positive timestep and nonnegative gains and tension limits')

    damping = kd + timestep * kp
    command = preload + differential * np.array([1, -1], dtype=dtype)
    bias = command + kp * (length - rest) + damping * velocity
    transpose = moment.swapaxes(1, 2)
    mobility = moment @ _chol.solve(factor, transpose)
    external = _chol.solve(factor, timestep * applied)
    fixed, tension = _bounds((timestep * damping)[..., None] * mobility,
                             bias + damping * _mv(moment, external), limit)

    feedback = np.where(fixed, 0, timestep * damping)
    effective = inertia + transpose @ (feedback[..., None] * moment)
    load = applied - _mv(transpose, np.where(fixed, tension, bias))
    lower, failed = _chol.factor(effective)
    if failed.any():
        raise ValueError('Expected positive definite effective inertia')
    delta = _chol.solve(lower, timestep * load)
    free = bias + damping * _mv(moment, delta)
    tension = np.where(fixed, tension, np.clip(free, 0, limit))
    return DriveResult(tension, tension > 0, -_mv(transpose, tension), delta)
