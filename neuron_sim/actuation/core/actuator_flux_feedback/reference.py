"""Temperature-dependent DC motor flux and winding current feedback."""

from typing import NamedTuple

import numpy as np


class FluxFeedbackResult(NamedTuple):
    retention: np.ndarray
    flux: np.ndarray
    actuator_velocity: np.ndarray
    back_emf: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    copper_loss: np.ndarray
    history: np.ndarray


def run(actuator_moment, qvel, voltage, previous, temperature, retention, timestep, *,
        resistance, inductance, voltage_limit, current_limit, nominal_flux, flux_range,
        reference_temperature, temperature_coeff, demag_onset, demag_coeff) -> FluxFeedbackResult:
    """Advance one constant-speed step using the supplied winding temperature (°C).

    Moment (nenv, nu, nv), qvel (nenv, nv), voltage and states (nenv, nu)
    share float32 or float64 with per-motor parameters (nu,) and flux_range
    (nu, 2). Start retention at one; feed retention and history back as
    retention and previous current. Above demag_onset each excess kelvin
    costs demag_coeff of nominal flux at the hottest exposure to date.
    Repeated exposure does not compound. The signed fractional temperature_coeff
    (/K) acts reversibly on retained flux; only the result is range limited.

    Flux in SI is both V/(rad/s) and N m/A. Clamp terminal voltage before
    integrating the RL equation over timestep (s); zero inductance implies
    immediate equilibrium. Limit end current before torque and power (W).
    Negative shaft power means mechanical energy enters the motor.
    """
    nenv, nu, nv = actuator_moment.shape
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64) or qvel.shape != (nenv, nv):
        raise ValueError('expected float32 or float64 qvel of shape (nenv, nv)')
    states = voltage, previous, temperature, retention
    params = (resistance, inductance, voltage_limit, current_limit, nominal_flux,
              reference_temperature, temperature_coeff, demag_onset, demag_coeff)
    if any(state.shape != (nenv, nu) for state in states):
        raise ValueError('expected (nenv, nu) voltage and states')
    if flux_range.shape != (nu, 2) or any(param.shape != (nu,) for param in params):
        raise ValueError('expected (nu, 2) flux range and (nu,) motor parameters')
    for field in (actuator_moment, qvel, *states, *params, flux_range):
        if field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('expected finite arrays in qvel precision')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    if np.any(resistance <= 0) or np.any(inductance < 0):
        raise ValueError('expected positive resistance and nonnegative inductance')
    if np.any(voltage_limit < 0) or np.any(current_limit < 0):
        raise ValueError('expected nonnegative voltage and current limits')
    lower, upper = flux_range.T
    if np.any((lower < 0) | (upper < lower) | (nominal_flux < 0) | (demag_coeff < 0)):
        raise ValueError('expected ordered flux bounds and nonnegative flux and demagnetization coefficient')
    if np.any((retention < 0) | (retention > 1)):
        raise ValueError('expected retention in [0, 1]')

    damage = demag_coeff * np.maximum(temperature - demag_onset, 0)
    retained = np.minimum(retention, np.maximum(1 - damage, 0))
    reversible = 1 + temperature_coeff * (temperature - reference_temperature)
    flux = np.clip(nominal_flux * retained * reversible, lower, upper)
    velocity = (actuator_moment @ qvel[..., None])[..., 0]
    back_emf = flux * velocity
    applied = np.clip(voltage, -voltage_limit, voltage_limit)
    equilibrium = (applied - back_emf) / resistance
    dynamic = inductance > 0
    exponent = -dt * resistance / np.where(dynamic, inductance, 1)
    transient = previous * np.exp(exponent) - equilibrium * np.expm1(exponent)
    current = np.clip(np.where(dynamic, transient, equilibrium), -current_limit, current_limit)
    force = flux * current
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return FluxFeedbackResult(retained, flux, velocity, back_emf, applied, current, force, load,
                              velocity * force, resistance * current**2, current.copy())
