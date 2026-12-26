"""Per-environment trajectory clocks and implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled
from neuron_sim.actuation.pd.trajectory_implicit_pd import reference as trajectory_implicit_pd


class ClockState(NamedTuple):
    time: np.ndarray
    target_time: np.ndarray
    rate: np.ndarray
    paused: np.ndarray


class StepResult(NamedTuple):
    state: ClockState
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    qpos: np.ndarray


def step(inertia, qpos, qvel, key_time, key_qpos, key_qvel, kp, kd, timestep, *,
         state=None, pause=False, reset=False, speed=1, slew=1, force_min=-np.inf,
         force_max=np.inf, enabled=True, qfrc_applied=0):
    """Advance one physical step, sampling the shared Hermite path at step end.

    Clock inputs are scalars or (nenv,). Start at rest at the first key.
    Pause stops playback immediately; on release and speed changes, rate
    approaches nonnegative speed linearly at slew units per physical second.
    Reset clears both clocks and pause history for that row instead of ticking;
    supply the new episode's physical inputs. Even on reset or pause the joint
    solve takes a full timestep. Feed back state, qpos and qvel on the next call.
    Other shapes and force limits follow implicit_pd_coupled.step.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("Expected batched float32 or float64 inertia")
    batch = inertia.shape[:1]
    key_time, key_qpos, key_qvel = (np.asarray(value, dtype=dtype) for value in (key_time, key_qpos, key_qvel))
    if (key_time.ndim != 1 or key_time.size < 2 or not np.isfinite(key_time).all()
            or np.any(np.diff(key_time) <= 0) or key_qpos.shape != (key_time.size, inertia.shape[1])
            or key_qvel.shape != key_qpos.shape):
        raise ValueError("Expected increasing key times and matching (nkey, nv) positions and velocities")

    if state is None:
        state = ClockState(0, key_time[0], 0, False)
    dt, speed, slew, time, target_time, rate = (
        np.broadcast_to(np.asarray(value, dtype=dtype), batch)
        for value in (timestep, speed, slew, state.time, state.target_time, state.rate)
    )
    pause, reset, paused = (np.broadcast_to(np.asarray(mask, dtype=bool), batch)
                            for mask in (pause, reset, state.paused))
    if not all(np.isfinite(value).all() for value in (dt, speed, slew, time, target_time, rate)) or np.any(
            (dt <= 0) | (speed < 0) | (slew <= 0) | (rate < 0)):
        raise ValueError("Expected finite clocks, positive timestep and slew, and nonnegative speeds")

    start = np.where(paused, 0, rate)
    change = speed - start
    ramp = np.minimum(dt, np.abs(change) / slew)
    end = np.where(np.abs(change) <= slew * dt, speed, start + np.sign(change) * slew * dt)
    advance = (start + end) * ramp / 2 + end * (dt - ramp)
    target_time = np.minimum(key_time[-1], target_time + np.where(pause, 0, advance))
    target_time = np.where(reset, key_time[0], target_time)
    rate = np.where(reset | pause | (target_time >= key_time[-1]), 0, end)
    state = ClockState(np.where(reset, 0, time + dt), target_time, rate, pause & ~reset)

    target_qpos, tangent, _ = trajectory_implicit_pd._sample(target_time, key_time, key_qpos, key_qvel)
    target_qvel = tangent * rate[:, None]
    qpos, qvel = np.asarray(qpos, dtype=dtype), np.asarray(qvel, dtype=dtype)
    raw, force, qacc = implicit_pd_coupled.step(
        inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, dt,
        force_min, force_max, enabled,
    )
    qvel = qvel + dt[:, None] * qacc
    qpos = qpos + dt[:, None] * qvel
    return StepResult(state, target_qpos, target_qvel, raw, force, qacc, qvel, qpos)
