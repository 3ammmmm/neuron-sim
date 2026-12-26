"""Causal multi-source position and velocity feedback for coupled implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class Samples(NamedTuple):
    value: np.ndarray
    time: np.ndarray
    confidence: np.ndarray | float = 1.0
    valid: np.ndarray | bool = True
    max_age: np.ndarray | float = np.inf
    available: np.ndarray | bool = True


class History(NamedTuple):
    value: np.ndarray
    time: np.ndarray
    confidence: np.ndarray


class StepResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    qpos_valid: np.ndarray
    qvel_valid: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    state: tuple[History, History]


def _align(samples, history, now, shape):
    values = np.asarray(samples.value, dtype=now.dtype)
    if values.ndim != 4 or values.shape[:2] != shape:
        raise ValueError('Expected measurements (nenv, nv, sources, packets)')
    slots = values.shape[:-1]
    times = np.broadcast_to(np.asarray(samples.time, dtype=now.dtype), values.shape)
    weights = np.broadcast_to(np.asarray(samples.confidence, dtype=now.dtype), values.shape)
    valid = np.broadcast_to(samples.valid, values.shape)
    available = np.broadcast_to(samples.available, slots)
    limit = np.broadcast_to(np.asarray(samples.max_age, dtype=now.dtype), slots)
    if valid.dtype != np.bool_ or available.dtype != np.bool_ or not np.all(limit >= 0):
        raise ValueError('Expected boolean masks and nonnegative source lifetimes')

    if history is None:
        value = np.zeros(slots, now.dtype)
        time = np.full(slots, -np.inf, now.dtype)
        confidence = np.zeros(slots, now.dtype)
    else:
        if any(field.shape != slots or field.dtype != now.dtype for field in history):
            raise ValueError('History must match environment, axis, source and precision')
        value, time, confidence = (field.copy() for field in history)

    for packet in range(values.shape[-1]):
        stamp = times[..., packet]
        reading = values[..., packet]
        weight = weights[..., packet]
        accept = (available & valid[..., packet] & np.isfinite(reading) & np.isfinite(stamp)
                  & np.isfinite(weight) & (weight > 0) & (stamp > time) & (stamp <= now)
                  & (now - stamp <= limit))
        np.copyto(value, reading, where=accept)
        np.copyto(time, stamp, where=accept)
        np.copyto(confidence, weight, where=accept)

    live = available & (confidence > 0) & (time <= now) & (now - time <= limit)
    weight = np.where(live, confidence, 0)
    total = weight.sum(axis=-1)
    fused = np.divide((weight * value).sum(axis=-1), total, out=np.zeros_like(total), where=total > 0)
    return fused, total > 0, History(value, time, confidence)


def step(inertia, position, velocity, control_time, target_qpos, target_qvel, kp, kd, qfrc_applied,
         timestep, force_min=-np.inf, force_max=np.inf, enabled=True, *, state=None):
    """Hold each source at control_time, fuse independently, then apply implicit_pd_coupled.step.

    position and velocity are Samples with value (environment, axis, source, packet).
    Source index is a stable identity; the two streams may have different sizes.
    time, confidence and valid broadcast to value; max_age and available broadcast
    to its first three axes. An unavailable source neither updates nor contributes.
    A missing/bad packet leaves prior history usable until its inclusive age limit.
    Newest eligible timestamp wins; ties keep the first accepted reading. Future
    packets are discarded, not queued. Pass state back at nondecreasing scalar or
    per-environment control times. Empty history has time -inf and confidence zero.

    Each live source votes once with positive finite confidence. Missing channels
    return zero and false. Both channels must be valid to drive an enabled axis;
    external forces and inertia coupling still apply to all axes.
    """
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.dtype not in (np.float32, np.float64):
        raise ValueError('Expected batched float32 or float64 inertia')
    shape = inertia.shape[:2]
    now = np.broadcast_to(np.asarray(control_time, dtype=inertia.dtype), (shape[0],))[:, None, None]
    if not np.isfinite(now).all():
        raise ValueError('Expected finite control times')
    previous_pos, previous_vel = (None, None) if state is None else state
    qpos, pos_valid, pos_history = _align(position, previous_pos, now, shape)
    qvel, vel_valid, vel_history = _align(velocity, previous_vel, now, shape)
    active = pos_valid & vel_valid & np.broadcast_to(enabled, shape)
    raw, force, qacc = implicit_pd_coupled.step(
        inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied,
        timestep, force_min, force_max, active,
    )
    return StepResult(qpos, qvel, pos_valid, vel_valid, raw, force, qacc, (pos_history, vel_history))
