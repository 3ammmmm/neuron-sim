"""Two-range current sensing and PI winding control."""

from typing import NamedTuple

import numpy as np


class CurrentFeedbackResult(NamedTuple):
    wide: np.ndarray
    code: np.ndarray
    saturated: np.ndarray
    measured: np.ndarray
    voltage: np.ndarray
    limited: np.ndarray
    integral: np.ndarray
    current: np.ndarray
    valid: np.ndarray


def run(current, wide, integral, target, back_emf, timestep, *, thresholds, zero, gain, max_code,
        kp, ki, voltage_limit, resistance, inductance) -> CurrentFeedbackResult:
    """Sample before driving; feed current, wide and integral back on the next call.

    Frames are (environment, motor), wide is boolean and integral is in volts.
    All floats share frame precision. Per motor, thresholds are [low, high]
    in amps: enter wide at |I| >= high, leave at |I| <= low. Integer zero
    codes have columns [narrow, wide]; gain adds a final [negative, positive]
    axis in codes/A. Clip to [0, max_code] and round ties toward higher codes.

    Remaining parameters are motor vectors. Use the old integral for this
    voltage, blocking integration that would deepen clipping. Hold back EMF
    and voltage constant for the RL step (instant equilibrium for L=0).
    Invalid rows retain finite history (nonfinite entries become zero),
    return code -1 and zero diagnostics. Invalid shared settings raise.
    """
    dtype = current.dtype
    if current.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected a float32 or float64 frame')
    shape = current.shape
    motors = (shape[1],)
    frames = current, integral, target, back_emf
    if wide.shape != shape or wide.dtype != np.bool_ or any(
            field.shape != shape or field.dtype != dtype for field in frames):
        raise ValueError('inconsistent frame shapes or dtypes')
    dt = np.asarray(timestep, dtype=dtype)
    vectors = kp, ki, voltage_limit, resistance, inductance
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected a finite nonnegative scalar timestep')
    if any(field.shape != motors for field in vectors) or thresholds.shape != motors + (2,) or (
            gain.shape != motors + (2, 2)):
        raise ValueError('inconsistent motor or range shapes')
    if any(field.dtype != dtype or not np.isfinite(field).all() or (field < 0).any()
           for field in (*vectors, thresholds, gain)):
        raise ValueError('expected finite nonnegative settings in frame precision')
    low, high = thresholds.T
    if np.any(low >= high) or np.any(gain == 0) or np.any(resistance == 0):
        raise ValueError('expected ordered thresholds and positive gains and resistance')
    if (zero.shape != motors + (2,) or max_code.shape != motors or zero.dtype.kind not in 'iu'
            or max_code.dtype.kind not in 'iu' or np.any(max_code > 2 ** np.finfo(dtype).nmant)
            or np.any(zero <= 0) or np.any(zero >= max_code[:, None])):
        raise ValueError('expected interior integer zero codes and representable half steps')

    valid = np.logical_and.reduce([np.isfinite(field).all(axis=1) for field in frames])
    selected = np.where(wide, np.abs(current) > low, np.abs(current) >= high)
    motor = np.arange(shape[1])
    index = selected.astype(np.intp)
    origin = zero[motor, index].astype(dtype)
    slope = gain[motor, index, (current >= 0).astype(np.intp)]
    last = max_code.astype(dtype)
    with np.errstate(all='ignore'):
        raw = origin + slope * current
        saturated = (raw < 0) | (raw > last)
        sample = np.clip(raw, 0, last)
        base = np.floor(sample)
        code = base + (sample - base >= 0.5)
        measured = (code - origin) / slope
        error = target - measured
        demand = kp * error + integral
        voltage = np.clip(demand, -voltage_limit, voltage_limit)
        limited = demand != voltage
        block = limited & ((demand > 0) == (error > 0))
        updated = integral + dt * ki * np.where(block, 0, error)
        steady = (voltage - back_emf) / resistance
        dynamic = inductance > 0
        exponent = -dt * resistance / np.where(dynamic, inductance, 1)
        transient = current * np.exp(exponent) - steady * np.expm1(exponent)
        advanced = np.where(dynamic, transient, steady)

    for field in (raw, measured, error, demand, updated, steady, advanced):
        valid &= np.isfinite(field).all(axis=1)
    commit = valid[:, None]
    return CurrentFeedbackResult(
        np.where(commit, selected, wide), np.where(commit, code, -1).astype(np.int64),
        commit & saturated, np.where(commit, measured, 0), np.where(commit, voltage, 0), commit & limited,
        np.where(commit, updated, np.where(np.isfinite(integral), integral, 0)),
        np.where(commit, advanced, np.where(np.isfinite(current), current, 0)), valid)
