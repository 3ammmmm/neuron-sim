"""Single-chamber dry-air actuators with one-way supply and exhaust ports."""

from typing import NamedTuple

import numpy as np

_R = 287.0
_CV = 717.5
_CP = _CV + _R
_GAMMA = _CP / _CV
_CRITICAL = (2 / (_GAMMA + 1)) ** (_GAMMA / (_GAMMA - 1))


class PneumaticResult(NamedTuple):
    mass: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    mass_in: np.ndarray
    mass_out: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    valid: np.ndarray


def _flow(area, upstream, downstream, temperature):
    ratio = np.clip(downstream / upstream, _CRITICAL, 1)
    factor = 2 * _GAMMA / (_GAMMA - 1) * (1 - ratio ** ((_GAMMA - 1) / _GAMMA))
    return area * upstream * ratio ** (1 / _GAMMA) * np.sqrt(factor / (_R * temperature))


def run(mass, temperature, ctrl, actuator_length, next_length, actuator_moment, dt, *,
        dead_volume, piston_area, inlet_area, exhaust_area, supply_pressure, supply_temperature,
        exhaust_pressure, back_pressure, ambient=293.15, conductance=0) -> PneumaticResult:
    """Advance (nenv, nu) float32/64 mass (kg) and temperature (K) over dt seconds.

    Moment is (nenv, nu, nv); other inputs broadcast per chamber. Length (m)
    adds piston_area * length to dead_volume (m³). Signed ctrl clips to
    [-1, 1]: positive opens supply, negative exhaust, zero seals both.
    Port areas (m²) include discharge coefficients. mass_in and mass_out are
    nonnegative kg/s from start-of-step isentropic nozzles, capped at sonic
    flow. Use absolute pressures (Pa), wall conductance (W/K), explicit
    enthalpy fluxes, wall heat and p dV. End pressure drives the piston (N).

    Nonfinite inputs, nonpositive endpoint volumes, or nonphysical states
    (including an overlarge explicit step) invalidate only that chamber:
    keep input state, return zero pressure, rates and force, and valid=False.
    Retry with corrected inputs before advancing that chamber's length.
    """
    mass, temperature = map(np.asarray, (mass, temperature))
    dtype, shape = mass.dtype, mass.shape
    if mass.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 mass')
    if temperature.shape != shape or temperature.dtype != dtype:
        raise ValueError('temperature must match mass shape and precision')
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.ndim != 3 or moment.shape[:2] != shape:
        raise ValueError('expected (nenv, nu, nv) actuator_moment')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')

    fields = (ctrl, actuator_length, next_length, dead_volume, piston_area, inlet_area, exhaust_area,
              supply_pressure, supply_temperature, exhaust_pressure, back_pressure, ambient, conductance)
    params = [np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in fields]
    (ctrl, length, end, dead, area, inlet, exhaust, supply, source_temp, sink, back, wall, heat_coeff) = params
    valid = np.isfinite(moment).all(axis=-1)
    for value in (mass, temperature, *params):
        valid &= np.isfinite(value)
    valid &= ((mass > 0) & (temperature > 0) & (dead >= 0) & (area > 0) & (inlet >= 0) & (exhaust >= 0)
              & (supply > 0) & (source_temp > 0) & (sink >= 0) & (back >= 0) & (wall > 0) & (heat_coeff >= 0))
    with np.errstate(all='ignore'):
        volume = dead + area * length
        end_volume = dead + area * end
        initial = mass * _R * temperature / volume
        rate_in = _flow(inlet * np.clip(ctrl, 0, 1), supply, initial, source_temp)
        rate_out = _flow(exhaust * np.clip(-ctrl, 0, 1), initial, sink, temperature)
        updated = mass + dt * (rate_in - rate_out)
        heat = heat_coeff * (wall - temperature)
        work = initial * (end_volume - volume)
        net = rate_in * (_CP * source_temp - _CV * temperature) - rate_out * _R * temperature
        final = temperature + (dt * (net + heat) - work) / (_CV * updated)
        pressure = updated * _R * final / end_volume
        force = (pressure - back) * area
        load = moment * force[..., None]
    for value in (volume, end_volume, initial, updated, final, pressure):
        valid &= np.isfinite(value) & (value > 0)
    valid &= np.isfinite(force) & np.isfinite(load).all(axis=-1)
    generalized = np.where(valid[..., None], load, 0).sum(axis=1)
    return PneumaticResult(np.where(valid, updated, mass), np.where(valid, final, temperature),
                           np.where(valid, pressure, 0), np.where(valid, rate_in, 0), np.where(valid, rate_out, 0),
                           np.where(valid, force, 0), generalized, valid)
