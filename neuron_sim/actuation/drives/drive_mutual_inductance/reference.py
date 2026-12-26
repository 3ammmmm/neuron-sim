"""Backward Euler for groups of magnetically coupled motor windings."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class WindingResult(NamedTuple):
    actuator_velocity: np.ndarray
    back_emf: np.ndarray
    raw_current: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    copper_loss: np.ndarray
    qfrc_actuator: np.ndarray
    bad_env: np.ndarray


def _invalid(matrix):
    """Check the original L before resistance or disconnection can hide a bad pivot."""
    bad = ~np.isfinite(matrix).all(axis=(-2, -1)) | (matrix != matrix.swapaxes(-2, -1)).any(axis=(-2, -1))
    work = np.where(bad[..., None, None], 0, matrix)
    for column in range(matrix.shape[-1]):
        pivot = work[..., column, column]
        bad |= (pivot <= 0) | ~np.isfinite(pivot)
        tail = np.where(bad[..., None], 0, work[..., column + 1:, column])
        multiplier = tail / np.where(bad, 1, pivot)[..., None]
        work[..., column + 1:, column + 1:] -= multiplier[..., :, None] * tail[..., None, :]
    return bad.any(axis=1)


def run(actuator_moment, qvel, current, voltage, resistance, inductance, timestep,
        emf_constant, torque_constant, current_limit=np.inf, enabled=True) -> WindingResult:
    """Advance current (env, group, winding), without changing the input state.

    Moment adds a trailing dof axis; qvel is (env, dof). L broadcasts over
    (env, group, winding, winding), timestep is scalar, other parameters
    broadcast over current. Use singleton trailing axes for group scalars.
    Open windings have zero current at both endpoints and no output. On the
    closed submatrix solve (L + h diag(R)) i' = L i + h (V - Ke J qvel).
    Clip once to +/- current_limit, then commit torque and loss without refit.
    A nonfinite, asymmetric or non-SPD L in any group (even open) flags the
    whole environment and zeros all its outputs, as does a failed solve.
    """
    moment, speed, current = map(np.asarray, (actuator_moment, qvel, current))
    dtype = current.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or speed.dtype != dtype:
        raise ValueError('expected matching float32 or float64 state')
    nenv, groups, width = current.shape
    if moment.shape[:-1] != current.shape or speed.shape != (nenv, moment.shape[-1]):
        raise ValueError('inconsistent state shapes')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    voltage, resistance, ke, kt, limit = (
        np.broadcast_to(np.asarray(value, dtype=dtype), current.shape)
        for value in (voltage, resistance, emf_constant, torque_constant, current_limit)
    )
    if not np.all(np.isfinite(resistance) & (resistance >= 0) & (limit >= 0)):
        raise ValueError('expected finite nonnegative resistance and nonnegative current limit')
    matrix = np.broadcast_to(np.asarray(inductance, dtype=dtype), current.shape + (width,))
    if np.shape(inductance)[-2:] != (width, width):
        raise ValueError('expected square inductance blocks')
    with np.errstate(over='ignore', invalid='ignore'):
        bad = _invalid(matrix)
    active = np.broadcast_to(np.asarray(enabled, dtype=bool), current.shape) & ~bad[:, None, None]
    moment = np.where(active[..., None], moment, 0)
    velocity = (moment * speed[:, None, None, :]).sum(axis=-1)
    emf = np.where(active, ke, 0) * velocity
    system = np.where(active[..., :, None] & active[..., None, :], matrix, 0)
    rhs = (system @ np.where(active, current, 0)[..., None])[..., 0] + dt * (np.where(active, voltage, 0) - emf)
    diagonal = np.arange(width)
    system[..., diagonal, diagonal] += np.where(active, dt * resistance, 1)
    lower, failed = _chol.factor(system.reshape(nenv * groups, width, width))
    raw = _chol.solve(lower, rhs.reshape(nenv * groups, width)).reshape(current.shape)
    bad |= failed.reshape(nenv, groups).any(axis=1) | ~np.isfinite(raw).all(axis=(1, 2))
    active &= ~bad[:, None, None]
    raw = np.where(active, current if dt == 0 else raw, 0)
    committed = np.clip(raw, -limit, limit)
    force = np.where(active, kt, 0) * committed
    loss = resistance * committed**2
    generalized = (moment * force[..., None]).sum(axis=(1, 2))
    return WindingResult(np.where(active, velocity, 0), np.where(active, emf, 0), raw, committed,
                         force, loss, generalized, bad)
