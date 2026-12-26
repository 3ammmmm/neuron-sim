"""Periodic shaft torque and signed mechanical work for batched motors."""

from typing import NamedTuple

import numpy as np


class TorqueRippleResult(NamedTuple):
    electrical_angle: np.ndarray
    cogging_torque: np.ndarray
    current_ripple: np.ndarray
    actuator_force: np.ndarray
    actuator_velocity: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    mechanical_work: np.ndarray


def run(actuator_moment, qvel, mechanical_angle, current, base_torque, pole_pairs, initial_phase,
        orders, cogging_amplitude, cogging_phase, current_amplitude, current_phase,
        timestep, valid=True) -> TorqueRippleResult:
    """Add cogging (Nm) and signed current times ripple (Nm/A) to base torque.

    Shaft states are (nenv, nu), moment (nenv, nu, nv), qvel (nenv, nv).
    Unwrapped electrical radians = pole_pairs (nu,) * shaft radians +
    initial_phase (broadcastable to shaft states). Each (nu, nh) spectrum
    sums amplitude * sin(order * electrical_angle + phase) with positive
    integer orders shared by the two spectra. Empty spectra are allowed.
    Real arrays share qvel precision. Boolean valid broadcasts to shaft
    states; disabled slots output zero and contribute nothing. Work per
    shaft assumes constant sampled power over the scalar timestep (s).
    """
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    dtype = qvel.dtype
    states = mechanical_angle, current, base_torque
    tables = cogging_amplitude, cogging_phase, current_amplitude, current_phase
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (actuator_moment, *states, *tables)):
        raise ValueError('expected matching float32 or float64 arrays')
    if qvel.shape != (nenv, nv) or any(field.shape != shape for field in states):
        raise ValueError('inconsistent motor state or velocity shape')
    if pole_pairs.shape != (nu,) or orders.ndim != 2 or orders.shape[0] != nu:
        raise ValueError('expected (nu,) pole pairs and (nu, nh) orders')
    if any(field.dtype.kind not in 'iu' or np.any(field <= 0) for field in (pole_pairs, orders)):
        raise ValueError('pole pairs and harmonic orders must be positive integers')
    if any(field.shape != orders.shape or not np.isfinite(field).all() for field in tables):
        raise ValueError('expected finite harmonic tables matching orders')
    phase = np.broadcast_to(np.asarray(initial_phase, dtype=dtype), shape)
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step < 0 or not np.isfinite(phase).all():
        raise ValueError('expected finite initial phase and nonnegative finite scalar timestep')
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')

    moment = np.where(valid[..., None], actuator_moment, 0)
    angle = np.where(valid, mechanical_angle, 0) * pole_pairs.astype(dtype) + np.where(valid, phase, 0)
    argument = angle[..., None] * orders.astype(dtype)
    cogging = np.sum(cogging_amplitude * np.sin(argument + cogging_phase), axis=-1)
    cogging = np.where(valid, cogging, 0)
    ripple = np.where(valid, current, 0) * np.sum(current_amplitude * np.sin(argument + current_phase), axis=-1)
    force = np.where(valid, base_torque, 0) + cogging + ripple
    velocity = (moment @ qvel[..., None])[..., 0]
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    power = force * velocity
    return TorqueRippleResult(angle, cogging, ripple, force, velocity, load, power, power * step)
