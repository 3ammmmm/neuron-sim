"""Bounded drive drift and constant-speed winding response."""

from typing import NamedTuple

import numpy as np


class DriveHistory(NamedTuple):
    parameters: np.ndarray
    current: np.ndarray


class DriftResult(NamedTuple):
    history: DriveHistory
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    copper_loss: np.ndarray
    viscous_loss: np.ndarray


def drive_parameter_drift(actuator_moment, qvel, voltage, timestep, baseline, bounds, tau, sigma,
                          inductance, voltage_limit, current_limit, innovation, *, mixing=None,
                          history=None, frozen=False, reset=False):
    """Advance one frame without writing inputs. Pass result.history back to resume.

    Parameter order is resistance, SI torque/back-EMF constant, viscous loss
    coefficient. Baseline, tau and sigma are (D,3), bounds (D,3,2). Each
    parameter follows an OU step with decay exp(-dt/tau) and innovation
    scale sigma*sqrt(1-decay**2). Clip the state itself, not just its output.
    External centered unit-variance samples (E,G) use a (D,3,G) factor, or
    G=3*D independent columns in motor-major order. Factor row norms scale sigma.

    Moment (E,D,V), qvel (E,V), voltage (E,D), limits and inductance (D,)
    share precision with history ((E,D,3), (E,D)). Timestep and masks are
    scalar or (E,). Reset starts from baseline and zero current before the
    frame. Frozen rows hold both histories but evaluate load at current speed.
    Zero dt holds drift and inductive current; zero L gives algebraic current.
    The caller owns stream addresses and episode reset, and can restore any
    subset by supplying the corresponding rows of a saved history and stream.
    """
    nenv, ndrive, nv = actuator_moment.shape
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')

    def check(array, shape):
        if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError(f'expected finite {dtype} array of shape {shape}')

    def mask(value):
        value = np.asarray(value)
        if value.dtype != np.bool_ or value.shape not in ((), (nenv,)):
            raise ValueError('expected scalar or per-environment boolean mask')
        return value.reshape(-1, 1)

    check(actuator_moment, (nenv, ndrive, nv))
    check(qvel, (nenv, nv))
    check(voltage, (nenv, ndrive))
    for field in (inductance, voltage_limit, current_limit):
        check(field, (ndrive,))
        if np.any(field < 0):
            raise ValueError('negative inductance or limit')
    for field in (baseline, tau, sigma):
        check(field, (ndrive, 3))
    check(bounds, (ndrive, 3, 2))
    lower, upper = bounds[..., 0], bounds[..., 1]
    if np.any(lower < 0) or np.any(lower[:, 0] == 0) or np.any((baseline < lower) | (baseline > upper)):
        raise ValueError('expected physical bounds containing baseline')
    if np.any(tau <= 0) or np.any(sigma < 0):
        raise ValueError('expected positive tau and nonnegative sigma')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.shape not in ((), (nenv,)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative scalar or per-environment timestep')
    dt = dt.reshape(-1, 1)
    frozen, reset = mask(frozen), mask(reset)
    shape = (nenv, ndrive, 3)
    if history is None:
        previous = np.broadcast_to(baseline, shape)
        current = np.zeros_like(voltage)
    else:
        check(history.parameters, shape)
        check(history.current, voltage.shape)
        previous = np.where(reset[..., None], baseline, history.parameters)
        current = np.where(reset, dtype.type(0), history.current)
        if np.any((previous < lower) | (previous > upper)) or np.any(np.abs(current) > current_limit):
            raise ValueError('history outside physical limits')

    if mixing is None:
        check(innovation, (nenv, 3 * ndrive))
        noise = innovation.reshape(shape)
    else:
        if innovation.ndim != 2:
            raise ValueError('expected innovation matrix')
        check(innovation, (nenv, innovation.shape[1]))
        check(mixing, (ndrive, 3, innovation.shape[1]))
        noise = np.einsum('eg,dpg->edp', innovation, mixing)
    rate = dt[..., None] / tau
    candidate = baseline + (previous - baseline) * np.exp(-rate) + sigma * np.sqrt(-np.expm1(-2 * rate)) * noise
    parameters = np.where((frozen | (dt == 0))[..., None], previous, np.clip(candidate, lower, upper))
    resistance, constant, damping = np.moveaxis(parameters, -1, 0)
    velocity = (actuator_moment @ qvel[..., None])[..., 0]
    applied = np.clip(voltage, -voltage_limit, voltage_limit)
    equilibrium = (applied - constant * velocity) / resistance
    dynamic = inductance > 0
    exponent = -dt * resistance / np.where(dynamic, inductance, 1)
    transient = current * np.exp(exponent) - equilibrium * np.expm1(exponent)
    limited = np.clip(np.where(dynamic, transient, equilibrium), -current_limit, current_limit)
    current = np.where(frozen | (dynamic & (dt == 0)), current, limited)
    force = constant * current - damping * velocity
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return DriftResult(DriveHistory(parameters, current), velocity, force, load,
                       resistance * current**2, damping * velocity**2)
