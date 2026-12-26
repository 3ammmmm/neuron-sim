"""Fixed-frame block sweeps with irreversible, per-joint load failure."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_fixed import reference as maximal_fixed
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.vector_math import reference as _math


class BreakState(NamedTuple):
    step: int
    time: np.ndarray
    warm: np.ndarray
    duration: np.ndarray
    first_step: np.ndarray
    first_time: np.ndarray
    first_load: np.ndarray
    cause: np.ndarray

    @property
    def broken(self):
        return self.first_step >= 0


class BreakableResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    active: np.ndarray
    impulse: np.ndarray
    load: np.ndarray
    over: np.ndarray
    just_broken: np.ndarray
    state: BreakState


def initial_state(nenv, njoint, dtype):
    shape = (nenv, njoint)
    return BreakState(0, np.zeros(nenv, dtype), np.zeros((*shape, 6), dtype), np.zeros((*shape, 2), dtype),
                      np.full(shape, -1, np.int64), np.full(shape, -1, dtype), np.zeros((*shape, 2), dtype),
                      np.zeros((*shape, 2), bool))


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, body_id,
        local_pos, local_quat, ref_pos, ref_quat, limits, hold, *, state=None, beta=0, valid=True,
        iterations=1, fixed=False, kinematic=False) -> BreakableResult:
    """Advance one step from un-warmed body speeds; pass the returned state to the next step.

    Body inputs follow maximal_free_motion. Static body_id (joint, 2) specifies
    block order. Frames follow maximal_fixed with a joint axis after environment.
    beta and valid broadcast to (env, joint); limits and hold (seconds) to
    (env, joint, 2), ordered force then torque at the frame, not at the COM.
    Impulse is the net world six-vector on end 1, including warm start.

    Each strictly exceeded channel runs its own clock. Reaching hold commits
    the entire current step, records its zero-based index and end time, and
    drops the cache for subsequent steps. Inactive joints reset both clocks.
    first_step and first_time are -1 until failure; cause marks mature channels.
    """
    nenv, nbody = xpos.shape[:2]
    dtype = xpos.dtype
    body_id = np.asarray(body_id)
    if body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected integer body pairs')
    if np.any((body_id < 0) | (body_id >= nbody)) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct in-range bodies')
    shape = (nenv, len(body_id))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    valid = np.broadcast_to(valid, shape)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), shape)
    limits = np.broadcast_to(np.asarray(limits, dtype=dtype), (*shape, 2))
    hold = np.broadcast_to(np.asarray(hold, dtype=dtype), (*shape, 2))
    if valid.dtype != np.bool_ or iterations < 1 or not np.all(np.isfinite(dt)):
        raise ValueError('expected boolean valid, positive iterations and finite dt')
    if not np.all(limits >= 0) or not np.all(hold >= 0):
        raise ValueError('expected nonnegative limits and hold times')
    if state is None:
        state = initial_state(*shape, dtype)
    if state.warm.shape != (*shape, 6) or state.warm.dtype != dtype:
        raise ValueError('state must match joint batch and precision')

    free = maximal_free_motion.run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity,
                                   dt, fixed, kinematic)
    linear, spin = free.velocity, free.omega
    active = valid & ~state.broken
    impulse = np.zeros_like(state.warm)

    def project(joint, ends):
        return maximal_fixed.run(xpos[:, ends], xquat[:, ends], local_pos[:, joint], local_quat[:, joint],
                                 ref_pos[:, joint], ref_quat[:, joint], linear[:, ends], spin[:, ends],
                                 free.inv_inertia[:, ends], free.inv_mass[:, ends], beta[:, joint], dt,
                                 active[:, joint])

    for joint, ends in enumerate(body_id):
        if not np.any(active[:, joint]) or not np.any(state.warm[:, joint]):
            continue
        active[:, joint] &= ~project(joint, ends).no_response
        cached = np.where(active[:, joint, None], state.warm[:, joint], 0)
        impulse[:, joint] = cached
        arm = _math.rotate(local_pos[:, joint], xquat[:, ends])
        frame = _math.quat_mul(xquat[:, ends[0]], local_quat[:, joint, 0])
        arm[:, 0] += _math.rotate(ref_pos[:, joint], frame)
        pair = np.stack((-cached, cached), axis=1)
        linear[:, ends] += free.inv_mass[:, ends, None] * pair[..., :3]
        angular = pair[..., 3:] + np.cross(arm, pair[..., :3])
        spin[:, ends] += (free.inv_inertia[:, ends] @ angular[..., None])[..., 0]

    for _ in range(iterations):
        for joint, ends in enumerate(body_id):
            if not np.any(active[:, joint]):
                continue
            result = project(joint, ends)
            active[:, joint] &= ~result.no_response
            impulse[:, joint] += result.impulse
            linear[:, ends], spin[:, ends] = result.velocity, result.omega

    load = np.linalg.norm(impulse.reshape(*shape, 2, 3), axis=-1) / dt[:, None, None]
    over = active[..., None] & (load > limits)
    duration = np.where(over, state.duration + dt[:, None, None], 0)
    mature = over & (duration >= hold)
    event = mature.any(axis=-1)
    time = state.time + dt
    next_state = BreakState(state.step + 1, time, np.where(event[..., None], 0, impulse), duration,
                            np.where(event, state.step, state.first_step),
                            np.where(event, time[:, None], state.first_time),
                            np.where(event[..., None], load, state.first_load), state.cause | mature)

    dynamic = free.inv_mass[..., None] > 0
    position = np.where(dynamic, xpos + dt[:, None, None] * linear, xpos)
    axis, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(axis, dt[:, None] * speed)
    orientation = np.where(dynamic, _math.normalize(_math.quat_mul(delta, xquat)), xquat)
    return BreakableResult(position, orientation, linear, spin, active, impulse, load, over, event, next_state)
