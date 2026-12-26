"""Edge-aligned PWM winding dynamics at constant shaft speed."""

from typing import NamedTuple

import numpy as np

MAX_INTERVALS = 16


class MotorSwitchCycleResult(NamedTuple):
    actuator_velocity: np.ndarray
    current: np.ndarray
    phase: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    electrical_work: np.ndarray
    copper_loss: np.ndarray
    intervals: np.ndarray
    over_budget: np.ndarray


def _integrate(current, equilibrium, duration, resistance, inductance):
    """End current and integrals of i and i² for one constant voltage."""
    dynamic = inductance > 0
    exponent = duration * resistance / np.where(dynamic, inductance, 1)
    decay = np.where(dynamic, np.exp(-exponent), 0)
    rise = np.where(dynamic, -np.expm1(-exponent), 1)
    weight = np.divide(rise, exponent, out=np.ones_like(rise), where=exponent > 0)
    weight = np.where(dynamic, weight, 0)
    gain = 1 - weight
    small = dynamic & (exponent < 0.125)
    if small.any():
        ratio = exponent[small]
        series = np.ones_like(ratio)
        for divisor in range(11, 2, -1):
            series = 1 - ratio * series / divisor
        gain[small] = ratio * series / 2
    mean = current * weight + equilibrium * gain
    variance = (current - equilibrium)**2 * weight * (gain - rise / 2)
    return current * decay + equilibrium * rise, duration * mean, duration * (mean**2 + variance)


def run(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
        torque_constant, period, phase, duty) -> MotorSwitchCycleResult:
    """Advance one positive scalar step, with period and phase in seconds.

    Moment (nenv, nu, nv), qvel (nenv, nv), R/L/k (nu,) and all other
    arrays (nenv, nu) share float32 or float64. Voltage is signed and
    applied on [0, duty * period), zero otherwise. Speed and controls are
    held constant. Pass current and phase back as previous and phase.

    Forces are step averages; electrical_work (signed) and copper_loss
    are joules. Each positive interval ends at a duty edge, period wrap
    or step end. At most MAX_INTERVALS per motor are attempted. On overflow
    that motor retains its input state and contributes zero force and energy.
    """
    nenv, nu, nv = actuator_moment.shape
    dtype = qvel.dtype
    controls = voltage, previous, period, phase, duty
    params = resistance, inductance, torque_constant
    if dtype not in (np.float32, np.float64) or qvel.shape != (nenv, nv):
        raise ValueError('expected float32 or float64 velocity (nenv, nv)')
    if any(field.shape != (nenv, nu) for field in controls) or any(field.shape != (nu,) for field in params):
        raise ValueError('inconsistent motor shapes')
    for field in (actuator_moment, *controls, *params, qvel):
        if field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('expected finite arrays in qvel precision')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar timestep')
    if np.any(resistance <= 0) or np.any(inductance < 0):
        raise ValueError('expected positive resistance and nonnegative inductance')
    if np.any((phase < 0) | (phase >= period)) or np.any((duty < 0) | (duty > 1)):
        raise ValueError('expected 0 <= phase < period and 0 <= duty <= 1')

    velocity = (actuator_moment @ qvel[..., None])[..., 0]
    emf = torque_constant * velocity
    current = previous.copy()
    elapsed = np.zeros_like(phase)
    charge = np.zeros_like(phase)
    work = np.zeros_like(phase)
    heat = np.zeros_like(phase)
    intervals = np.zeros(phase.shape, np.int32)
    cycles = np.zeros_like(phase)
    edge = duty * period
    on = phase < edge
    start = -phase
    for _ in range(MAX_INTERVALS):
        active = elapsed < dt
        if not active.any():
            break
        wrap = ~on | (edge == period)
        boundary = np.where(wrap, (cycles + 1) * period - phase, start + edge)
        end = np.where(active, np.minimum(dt, boundary), dt)
        applied = np.where(on, voltage, 0)
        steady = (applied - emf) / resistance
        final, integral, square = _integrate(current, steady, end - elapsed, resistance, inductance)
        positive = end > elapsed
        current = np.where(positive, final, current)
        charge += integral
        work += applied * integral
        heat += resistance * square
        intervals += positive
        wrapped = active & wrap & (boundary <= dt)
        cycles += wrapped
        start = np.where(wrapped, boundary, start)
        on = wrap & (edge > 0)
        elapsed = end

    over = elapsed < dt
    force = np.where(over, 0, torque_constant * charge / dt)
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    next_phase = (dt - start) % period
    return MotorSwitchCycleResult(velocity, np.where(over, previous, current), np.where(over, phase, next_phase),
                                  force, load, np.where(over, 0, work), np.where(over, 0, heat), intervals, over)
