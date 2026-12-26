"""Local backward-Euler winding step, independent of the host layout."""

from typing import NamedTuple

import numpy as np


class WindingResult(NamedTuple):
    current: np.ndarray
    temperature: np.ndarray
    resistance: np.ndarray
    torque: np.ndarray
    heat: np.ndarray
    electrical_residual: np.ndarray
    thermal_residual: np.ndarray
    valid: np.ndarray


def run(voltage, actuator_velocity, current, temperature, timestep, *, resistance, reference_temperature,
        temperature_coefficient, inductance, torque_constant, ambient, capacity, conductance) -> WindingResult:
    """Advance matching (env, nu) float32/64 data; model values are scalar or (nu,).

    Hold terminal volts and shaft rad/s fixed over positive dt (s). Return
    end amps and degrees C for reuse together, torque (Nm), copper heat (J)
    before cooling, and signed residuals (V s and J) of the two equations:

        L (I-I0) + dt (R(T) I + k speed - V) = 0
        C (T-T0) + dt (G (T-ambient) - R(T) I²) = 0

    R(T) = resistance * (1 + temperature_coefficient * (T-reference_temperature)).
    Eliminate I and bisect the rise above passive cooling: rise/R increases
    while I² decreases. Heat is bounded by drive times passive current and,
    for L > 0, by drive²/(4L) since (L + dt R)² >= 4 L dt R.
    Require positive resistance at entry and after passive cooling. Invalid
    slots (including nonfinite or unresolved solutions) return zeros and
    valid=False; reset before reuse. Zero current alone is not an error.
    """
    volts, speed, previous, start = map(np.asarray, (voltage, actuator_velocity, current, temperature))
    dtype = volts.dtype
    if volts.ndim != 2 or any(field.shape != volts.shape for field in (speed, previous, start)):
        raise ValueError('expected matching (env, nu) data')
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (speed, previous, start)):
        raise ValueError('expected matching float32 or float64 data')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite scalar timestep')

    def parameter(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), volts.shape[1:])

    model = tuple(map(parameter, (resistance, reference_temperature, temperature_coefficient,
                                  inductance, torque_constant, ambient, capacity, conductance)))
    rated, reference, alpha, inductance, constant, ambient, capacity, conductance = model
    valid = np.isfinite(volts)
    for field in (speed, previous, start, *model):
        valid &= np.isfinite(field)
    valid &= (rated > 0) & (alpha >= 0) & (inductance >= 0) & (constant >= 0) & (capacity > 0) & (conductance >= 0)

    def ohms(temp):
        return rated * (1 + alpha * (temp - reference))

    with np.errstate(all='ignore'):
        effective = capacity + dt * conductance
        passive = start + dt * conductance / effective * (ambient - start)
        drive = inductance * previous + dt * (volts - constant * speed)
        base = ohms(passive)
        valid &= (ohms(start) > 0) & (base > 0)

        lower = np.zeros_like(start)
        bound = np.maximum(inductance + dt * base, 4 * inductance)
        upper = drive * (drive / bound) / effective
        for _ in range(64):
            rise = lower + (upper - lower) * 0.5
            winding = ohms(passive + rise)
            amps = drive / (inductance + dt * winding)
            below = effective * rise < dt * winding * amps**2
            lower = np.where(below, rise, lower)
            upper = np.where(below, upper, rise)

        updated = passive + rise
        winding = ohms(updated)
        amps = drive / (inductance + dt * winding)
        heat = dt * winding * amps**2
        electrical = inductance * (amps - previous) + dt * (winding * amps + constant * speed - volts)
        thermal = capacity * (updated - start) + dt * conductance * (updated - ambient) - heat
        outputs = amps, updated, winding, constant * amps, heat, electrical, thermal
        for field in outputs:
            valid &= np.isfinite(field)
        valid &= (winding > 0) & (upper - lower <= 16 * np.finfo(dtype).eps * (1 + rise))
    return WindingResult(*(np.where(valid, field, 0) for field in outputs), valid)
