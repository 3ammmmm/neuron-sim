"""One batched IMU interval with externally supplied standard samples."""

from typing import NamedTuple

import numpy as np


class ImuNoiseResult(NamedTuple):
    reading: np.ndarray
    bias: np.ndarray
    white_consumed: np.ndarray
    walk_consumed: np.ndarray


def imu_noise_process(ideal, bias, white_sample, walk_sample, dt, density, walk_scale, mixing,
                      *, paused, valid, reset):
    """Advance (E, 6) readings and bias; feed returned bias into the next call.

    All floats share one precision. Each (6, 6) mixing row maps a standard
    sample vector to one axis before applying its (6,) strength. With dt
    in seconds, walk scales by sqrt(dt) and white by its reciprocal.

    Boolean (E,) reset clears history first. Paused rows consume neither
    sample and may have zero dt. Running rows always advance bias, but
    only valid ones consume white and emit a reading using the new bias.
    Consumption is independent of strength. Absent readings are zero;
    unused sample and ideal rows may contain nonfinite placeholders.
    """
    ideal = np.asarray(ideal)
    if ideal.ndim != 2 or ideal.shape[1] != 6 or ideal.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 ideal readings of shape (E, 6)")
    rows = (len(ideal),)
    for mask in (paused, valid, reset):
        if np.shape(mask) != rows or np.asarray(mask).dtype != np.bool_:
            raise ValueError("expected one boolean paused, valid and reset bit per environment")
    walk_consumed = np.logical_not(paused)
    white_consumed = walk_consumed & valid

    def checked(name, value, shape, used=...):
        array = np.asarray(value)
        if array.shape != shape or array.dtype != ideal.dtype or not np.isfinite(array[used]).all():
            raise ValueError(f"expected finite {name} of shape {shape} and dtype {ideal.dtype} on used rows")
        return array

    dt = checked('dt', dt, rows)
    density = checked('density', density, (6,))
    walk_scale = checked('walk_scale', walk_scale, (6,))
    mixing = checked('mixing', mixing, (6, 6))
    if np.any(dt < 0) or np.any(dt[walk_consumed] == 0):
        raise ValueError("dt must be nonnegative and positive when running")
    if np.any(density < 0) or np.any(walk_scale < 0):
        raise ValueError("noise strengths must be nonnegative")
    checked('ideal', ideal, ideal.shape, white_consumed)
    white_sample = checked('white_sample', white_sample, ideal.shape, white_consumed)
    walk_sample = checked('walk_sample', walk_sample, ideal.shape, walk_consumed)
    next_bias = checked('bias', bias, ideal.shape, np.logical_not(reset)).copy()
    next_bias[np.asarray(reset)] = 0

    def mix(sample, consumed):
        return np.sum(mixing * sample[consumed, None, :], axis=-1)

    root = np.sqrt(dt[:, None])
    next_bias[walk_consumed] += mix(walk_sample, walk_consumed) * walk_scale * root[walk_consumed]
    white = mix(white_sample, white_consumed) * density / root[white_consumed]
    reading = np.zeros_like(ideal)
    reading[white_consumed] = ideal[white_consumed] + next_bias[white_consumed] + white
    return ImuNoiseResult(reading, next_bias, white_consumed, walk_consumed)
