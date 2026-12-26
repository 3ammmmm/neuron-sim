"""Electrically and thermally coupled windings within each drive."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.drive_mutual_inductance import reference as drive_mutual_inductance


class WindingHeatResult(NamedTuple):
    resistance: np.ndarray
    current_limit: np.ndarray
    current: np.ndarray
    copper_loss: np.ndarray
    temperature: np.ndarray
    actuator_force: np.ndarray
    torque: np.ndarray
    qfrc_actuator: np.ndarray
    bad_env: np.ndarray


def _advance(start, power, dt, capacity, ambient, cooling, links):
    """Integrate constant power in the symmetric C^(-1/2) G C^(-1/2) basis."""
    if dt == 0:
        return start
    net = power - cooling * (start - ambient)
    if not links.any():
        decay = cooling * (dt / capacity)
        gain = np.divide(-np.expm1(-decay), cooling, out=dt / capacity, where=decay != 0)
        return start + gain * net

    net += (links * (start[..., None, :] - start[..., :, None])).sum(axis=-1)
    network = -links
    index = np.arange(start.shape[-1])
    network[..., index, index] = cooling + links.sum(axis=-1)
    root = np.sqrt(capacity)
    rates, modes = np.linalg.eigh(network / (root[..., :, None] * root[..., None, :]))
    rates = np.maximum(rates, 0)
    decay = dt * rates
    gain = np.divide(-np.expm1(-decay), rates, out=np.full_like(rates, dt), where=decay != 0)
    projected = (modes.swapaxes(-2, -1) @ (net / root)[..., None])[..., 0]
    return start + (modes @ (gain * projected)[..., None])[..., 0] / root


def run(actuator_moment, qvel, current, temperature, voltage, resistance, inductance, timestep,
        emf_constant, torque_constant, current_limit, *, reference_temperature, temperature_coeff,
        capacity, ambient, conductance, coupling, onset, cutoff, enabled=True) -> WindingHeatResult:
    """Return committed current (A) and temperature (°C) for the next step.

    State is (env, drive, winding), matching drive_mutual_inductance.run.
    Per-winding parameters broadcast to state. Symmetric zero-diagonal
    coupling (W/K) adds a winding axis; conductance (W/K) is to ambient.
    At entry R = resistance * (1 + temperature_coeff * (T - reference_temperature)).
    The nominal current limit falls linearly from onset to zero at cutoff.
    Open windings contribute no current or torque but still exchange heat.
    Hold committed I²R (W) over timestep (s), with capacity in J/K.
    torque sums actuator_force (N m) within each drive before transmission.
    Invalid electrical systems retain the electrical solver's zero-output policy.
    """
    current, start = map(np.asarray, (current, temperature))
    shape, dtype = current.shape, current.dtype
    if current.ndim != 3 or start.shape != shape or dtype != start.dtype or dtype not in (np.float32, np.float64):
        raise ValueError('expected matching (env, drive, winding) float32 or float64 states')

    def parameter(value):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError('expected finite thermal parameters')
        return np.broadcast_to(array, shape)

    base, reference, alpha, capacity, ambient, cooling, onset, cutoff, limit = map(parameter, (
        resistance, reference_temperature, temperature_coeff, capacity, ambient, conductance, onset, cutoff,
        current_limit))
    if not np.isfinite(start).all() or np.any((capacity <= 0) | (cooling < 0) | (base < 0) | (limit < 0)):
        raise ValueError('invalid temperature, capacity, conductance, resistance or current limit')
    if np.any(onset >= cutoff):
        raise ValueError('onset must precede cutoff')
    links = np.asarray(coupling, dtype=dtype)
    if (links.shape[-2:] != (shape[-1], shape[-1]) or not np.isfinite(links).all() or np.any(links < 0)
            or links.diagonal(axis1=-2, axis2=-1).any() or not np.array_equal(links, links.swapaxes(-2, -1))):
        raise ValueError('expected symmetric nonnegative coupling with zero diagonal')
    links = np.broadcast_to(links, shape + (shape[-1],))
    actual = base * (1 + alpha * (start - reference))
    allowed = np.where(enabled, limit * np.clip((cutoff - start) / (cutoff - onset), 0, 1), 0)
    electrical = drive_mutual_inductance.run(actuator_moment, qvel, current, voltage, actual, inductance,
                                            timestep, emf_constant, torque_constant, allowed, enabled)
    updated = _advance(start, electrical.copper_loss, np.asarray(timestep, dtype=dtype), capacity,
                       ambient, cooling, links)
    bad = electrical.bad_env[:, None, None]
    force = electrical.actuator_force
    return WindingHeatResult(np.where(bad, 0, actual), np.where(bad, 0, allowed), electrical.current,
                             electrical.copper_loss, np.where(bad, 0, updated), force, force.sum(axis=-1),
                             electrical.qfrc_actuator, electrical.bad_env)
