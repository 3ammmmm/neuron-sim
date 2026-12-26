"""Dual-encoder observation and implicit load feedback for series-elastic pairs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.series_elastic_drive import reference as series_elastic_drive


class EncoderState(NamedTuple):
    angle: np.ndarray
    time: np.ndarray
    paired: np.ndarray


class Observation(NamedTuple):
    state: EncoderState
    valid: np.ndarray
    rate_valid: np.ndarray
    time: np.ndarray
    deflection: np.ndarray
    rate: np.ndarray
    spring_torque: np.ndarray
    damping_torque: np.ndarray
    load_torque: np.ndarray


class FeedbackResult(NamedTuple):
    observation: Observation
    unlimited: np.ndarray
    response: series_elastic_drive.SeriesElasticResult


def _parameter(value, shape, dtype):
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f'expected finite {shape} parameters in {dtype}')


def observe(angle, time, valid, zero, gear, stiffness, damping, state=None, *, reset=False) -> Observation:
    """Read unwrapped (environment, axis, rotor/load) samples, times and boolean flags.

    Subtract zero[axis, side] before applying signed rotor travel per load travel.
    Each side keeps its own time watermark. Only consecutive fresh pairs give
    interval velocities. Interpolate to the earlier endpoint if both intervals
    cover it; never extrapolate. A synchronous first pair gives spring only.
    Reset clears selected environments before sampling. Pass state back with
    unchanged calibration. Invalid outputs are zero; component torques are
    rotor-side magnitudes with sign, load_torque includes the gear factor.
    """
    dtype = angle.dtype
    if angle.ndim != 3 or angle.shape[-1] != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 angle pairs')
    if time.shape != angle.shape or time.dtype != dtype or valid.shape != angle.shape or valid.dtype != np.bool_:
        raise ValueError('expected matching times and boolean validity')
    nenv, nu, _ = angle.shape
    _parameter(zero, (nu, 2), dtype)
    for param in (gear, stiffness, damping):
        _parameter(param, (nu,), dtype)
    if np.any(gear == 0) or np.any(stiffness < 0) or np.any(damping < 0):
        raise ValueError('expected nonzero gear and nonnegative stiffness and damping')
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')
    if state is None:
        state = EncoderState(np.zeros_like(angle), np.full_like(time, -np.inf), np.zeros((nenv, nu), bool))
    if (state.paired.shape != (nenv, nu) or state.paired.dtype != np.bool_
            or any(field.shape != angle.shape or field.dtype != dtype for field in state[:2])):
        raise ValueError('encoder history mismatch')

    previous = np.where(reset[..., None], -np.inf, state.time)
    fresh = valid & np.isfinite(angle) & np.isfinite(time) & (time > previous)
    stamp = np.where(fresh, time, previous)
    position = np.where(fresh, angle, np.where(reset[..., None], 0, state.angle))
    paired = fresh.all(axis=-1)
    common = stamp.min(axis=-1)
    rate_valid = paired & state.paired & ~reset & (common >= previous.max(axis=-1))
    usable = rate_valid | (paired & (stamp[..., 0] == stamp[..., 1]))
    velocity = np.zeros_like(angle)
    velocity[rate_valid] = ((position[rate_valid] - state.angle[rate_valid])
                            / (stamp[rate_valid] - previous[rate_valid]))
    aligned = position - zero
    aligned[rate_valid] -= velocity[rate_valid] * (stamp[rate_valid] - common[rate_valid, None])
    stretch = np.where(usable, aligned[..., 0] - gear * aligned[..., 1], 0)
    rate = velocity[..., 0] - gear * velocity[..., 1]
    spring = stiffness * stretch
    damper = damping * rate
    return Observation(EncoderState(position, stamp, paired), usable, rate_valid, np.where(usable, common, 0),
                       stretch, rate, spring, damper, gear * (spring + damper))


def step(angle, time, valid, zero, rotor_velocity, deflection, qvel, ctrl, target_load, gain,
         qfrc_applied, load_invweight, timestep, gear, rotor_inertia, stiffness, damping, ctrlrange,
         state=None, *, reset=False) -> FeedbackResult:
    """Predict end load from observations, then advance the actual plant.

    Motor command = ctrl + gain * (target_load - predicted_load) / gear.
    Prediction uses backward Euler from observed stretch and relative rate,
    including both inertias and applied load. Without a rate use ctrl alone.
    Only the actual response clips the motor command. Data arrays are (E,A),
    gain is (A,); reset also zeros the true initial states.
    """
    obs = observe(angle, time, valid, zero, gear, stiffness, damping, state, reset=reset)
    shape = obs.valid.shape
    dtype = angle.dtype
    for field in (target_load, ctrl, qfrc_applied, load_invweight, qvel):
        _parameter(field, shape, dtype)
    for param in (gain, rotor_inertia):
        _parameter(param, gear.shape, dtype)
    dt = np.asarray(timestep, dtype=dtype)
    if (dt.ndim or not np.isfinite(dt) or dt < 0 or np.any(rotor_inertia <= 0)
            or np.any(load_invweight < 0) or np.any(gain < 0)):
        raise ValueError('invalid timestep, inertia or gain')

    feedback = np.where(obs.rate_valid, gain, 0)
    drive = ctrl + feedback * target_load / gear
    rotor_step = dt / rotor_inertia
    load_step = dt * gear * load_invweight
    impedance = damping + dt * stiffness
    free_rate = obs.rate + rotor_step * drive - load_step * qfrc_applied
    compliance = rotor_step * (1 + feedback) + gear * load_step
    predicted = (obs.spring_torque + impedance * free_rate) / (1 + impedance * compliance)
    unlimited = drive - feedback * predicted
    response = series_elastic_drive.step(rotor_velocity, deflection, qvel, unlimited, qfrc_applied,
                                         load_invweight, dt, gear, rotor_inertia, stiffness, damping,
                                         ctrlrange, reset=reset)
    return FeedbackResult(obs, unlimited, response)
