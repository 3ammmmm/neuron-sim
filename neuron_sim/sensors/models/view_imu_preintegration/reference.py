"""Batched left-endpoint IMU preintegration in the initial sensor frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class ImuDelta(NamedTuple):
    quat: np.ndarray
    vel: np.ndarray
    pos: np.ndarray
    elapsed: np.ndarray


def view_imu_preintegration(time, gyro, accel, state=None, *, gyro_bias=None, accel_bias=None,
                            length=None, reset=None) -> ImuDelta:
    """Integrate (N,T,3) local rates and specific forces over (N,T+1) time edges.

    Sample k holds on [time[k], time[k+1]); length (N,) counts valid intervals.
    Biases (N,3) are subtracted in sensor axes. All floats share one precision.
    The wxyz quaternion maps current axes into the interval's initial frame.
    Velocity and position start at zero; neither gravity nor initial velocity
    is added. Thus a stationary accelerometer accumulates negative gravity.

    Pass the result as state for the next block, repeating the shared edge.
    Only edge differences matter. Boolean reset (N,) starts a new reference
    before the block, even for empty prefixes. Inputs are not modified.
    """
    if gyro.ndim != 3 or gyro.shape[-1] != 3 or gyro.dtype not in (np.float32, np.float64):
        raise ValueError("gyro must be float32 or float64 (N,T,3)")
    nenv, steps, _ = gyro.shape
    dtype = gyro.dtype

    def check(value, shape):
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"expected {shape} with dtype {dtype}")
        return value

    check(time, (nenv, steps + 1))
    check(accel, gyro.shape)
    for bias in (gyro_bias, accel_bias):
        if bias is not None:
            check(bias, (nenv, 3))
    length = np.full(nenv, steps) if length is None else np.asarray(length)
    if length.shape != (nenv,) or length.dtype.kind not in 'iu' or np.any((length < 0) | (length > steps)):
        raise ValueError("length must count valid intervals in [0,T] per environment")
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError("reset must be a boolean vector")

    if state is None:
        quat = np.zeros((nenv, 4), dtype)
        quat[:, 0] = 1
        vel = np.zeros((nenv, 3), dtype)
        pos = np.zeros_like(vel)
        elapsed = np.zeros(nenv, dtype)
    else:
        quat = check(state.quat, (nenv, 4)).copy()
        vel = check(state.vel, (nenv, 3)).copy()
        pos = check(state.pos, (nenv, 3)).copy()
        elapsed = check(state.elapsed, (nenv,)).copy()
        quat[reset] = (1, 0, 0, 0)
        vel[reset] = pos[reset] = elapsed[reset] = 0

    for step in range(length.max(initial=0)):
        active = length > step
        dt = time[active, step + 1] - time[active, step]
        if not np.all(np.isfinite(dt) & (dt > 0)):
            raise ValueError("valid time edges must be finite and strictly increasing")
        rate = gyro[active, step]
        force = accel[active, step]
        if gyro_bias is not None:
            rate -= gyro_bias[active]
        if accel_bias is not None:
            force -= accel_bias[active]
        if not (np.isfinite(rate).all() and np.isfinite(force).all()):
            raise ValueError("valid corrected IMU readings must be finite")
        delta_vel = _math.rotate(force, quat[active]) * dt[:, None]
        pos[active] += (vel[active] + 0.5 * delta_vel) * dt[:, None]
        vel[active] += delta_vel
        quat[active] = _math.quat_integrate(quat[active], rate, dt)
        elapsed[active] += dt
    return ImuDelta(quat, vel, pos, elapsed)
