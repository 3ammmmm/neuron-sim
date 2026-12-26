"""Independent motor windings with tabulated nonlinear flux linkage."""

from typing import NamedTuple

import numpy as np


class FluxCurveResult(NamedTuple):
    flux: np.ndarray
    current: np.ndarray
    incremental_inductance: np.ndarray
    magnetic_energy: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    bad_env: np.ndarray


def _inverse(flux, currents, fluxes, slopes):
    segment = (flux[..., None] >= fluxes[..., 1:-1]).sum(axis=-1)

    def take(table, offset=0):
        return np.take_along_axis(table, (segment + offset)[..., None], axis=-1)[..., 0]

    inductance = take(slopes)
    left = flux - take(fluxes)
    right = flux - take(fluxes, 1)
    current = np.where(np.abs(left) <= np.abs(right), take(currents) + left / inductance,
                       take(currents, 1) + right / inductance)
    return current, inductance


def _energy(current, currents, slopes):
    """Integrate i d(flux) from zero current over the extended segments."""
    lower = currents[..., :-1].copy()
    upper = currents[..., 1:].copy()
    lower[..., 0] = -np.inf
    upper[..., -1] = np.inf
    start = np.clip(current.dtype.type(0), lower, upper)
    end = np.clip(current[..., None], lower, upper)
    return (0.5 * slopes * (end - start) * (end + start)).sum(axis=-1)


def run(actuator_moment, qvel, flux, voltage, resistance, current_table, flux_table,
        timestep, emf_constant, torque_constant) -> FluxCurveResult:
    """Advance (env, actuator) flux by h * (V - Ke J qvel - R i_old).

    Pass the returned flux directly to the next step. Moment adds a dof axis,
    qvel is (env, dof); tables broadcast over the state with a final knot axis.
    Other motor parameters broadcast over the state. Both axes of each signed
    curve must be finite and strictly increasing. Extend the first and last
    lines indefinitely; at interior knots use the right-hand d(flux)/di.
    One invalid curve zeros the entire environment and sets bad_env.
    """
    moment, speed, flux = map(np.asarray, (actuator_moment, qvel, flux))
    dtype = flux.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or speed.dtype != dtype:
        raise ValueError('expected matching float32 or float64 state')
    if (flux.ndim != 2 or moment.ndim != 3 or moment.shape[:-1] != flux.shape
            or speed.shape != (flux.shape[0], moment.shape[-1])):
        raise ValueError('inconsistent state shapes')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    voltage, resistance, ke, kt = (
        np.broadcast_to(np.asarray(value, dtype=dtype), flux.shape)
        for value in (voltage, resistance, emf_constant, torque_constant)
    )
    if not np.all(np.isfinite(resistance) & (resistance >= 0)):
        raise ValueError('expected finite nonnegative resistance')
    knots = np.shape(current_table)[-1:]
    if not knots or knots[0] < 2 or np.shape(flux_table)[-1:] != knots:
        raise ValueError('expected matching tables with at least two knots')
    currents, fluxes = (
        np.broadcast_to(np.asarray(table, dtype=dtype), flux.shape + knots)
        for table in (current_table, flux_table)
    )
    bad = np.zeros(flux.shape[0], dtype=bool)
    for table in (currents, fluxes):
        bad |= ~np.isfinite(table).all(axis=(1, 2)) | (table[..., 1:] <= table[..., :-1]).any(axis=(1, 2))
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        slopes = np.diff(fluxes) / np.diff(currents)
    bad |= (~np.isfinite(slopes) | (slopes <= 0)).any(axis=(1, 2))
    valid = ~bad[:, None, None]
    currents = np.where(valid, currents, 0)
    fluxes = np.where(valid, fluxes, 0)
    slopes = np.where(valid, slopes, 1)
    old, _ = _inverse(flux, currents, fluxes, slopes)
    velocity = (moment @ speed[..., None])[..., 0]
    updated = flux + dt * (voltage - ke * velocity - resistance * old)
    current, inductance = _inverse(updated, currents, fluxes, slopes)
    energy = _energy(current, currents, slopes)
    force = kt * current
    generalized = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    outputs = updated, current, inductance, energy, force, generalized
    return FluxCurveResult(*(np.where(bad[:, None], 0, value) for value in outputs), bad)
