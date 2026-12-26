"""Wake sleeping components before the first ordered joint sweep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_wake_solve.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_limit import reference as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_motor import reference as maximal_motor
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_kinematic_wake import reference as sleep_kinematic_wake


class History(NamedTuple):
    key: np.ndarray
    valid: np.ndarray
    impulse: np.ndarray


class WakeSolveResult(NamedTuple):
    source: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    active: np.ndarray
    no_response: np.ndarray
    history_slot: np.ndarray
    seed: np.ndarray
    impulse: np.ndarray
    state: sleep_commit.SleepState
    quiet_time: np.ndarray
    history: History
    flags: np.ndarray


def _restore(key, eligible, history, dtype):
    slots = np.full(eligible.shape, -1, np.int32)
    seed = np.zeros((*eligible.shape, 8), dtype)
    if history is None:
        return slots, seed
    if (history.valid.ndim != 2 or len(history.valid) != len(key) or history.valid.dtype != bool
            or history.key.shape != (*history.valid.shape, 4) or history.key.dtype.kind not in 'iu'
            or history.impulse.shape != (*history.valid.shape, 8) or history.impulse.dtype != dtype):
        raise ValueError('inconsistent joint history')
    for slot in range(key.shape[1]):
        match = history.valid & (history.key == key[:, slot:slot + 1]).all(axis=-1)
        env, old = np.nonzero(match & (eligible[:, slot] & (match.sum(axis=1) == 1))[:, None])
        slots[env, slot] = old
        seed[env, slot] = history.impulse[env, old]
    return slots, seed


def _replay(joint, pose, axis, projection, inverse, seed):
    """Apply the current Jacobian transpose, not last frame's velocity change."""
    _, xquat, anchors = pose
    inv_inertia, inv_mass = inverse
    arm = _math.rotate(anchors, xquat)
    push = seed[:, :3]
    twist = np.zeros_like(push)
    axial = (seed[:, 5] - seed[:, 6] + seed[:, 7])[:, None]
    if joint.kind == 'hinge':
        tangents = _math.rotate(np.stack(_math.orthogonals(axis), axis=1), xquat[:, :1])
        rows = np.cross(projection.axes[:, 1:2], tangents)
        twist = np.einsum('eri,er->ei', rows, seed[:, 3:5]) + projection.axes[:, 0] * axial
    elif joint.kind == 'slider':
        arm[:, 0] += projection.anchors[:, 1] - projection.anchors[:, 0]
        push = np.einsum('eri,er->ei', projection.frame[:, 1:], seed[:, :2]) + projection.frame[:, 0] * axial
        twist = seed[:, 2:5]
    pair = np.stack((-push, push), axis=1)
    torque = np.cross(arm, pair) + np.stack((-twist, twist), axis=1)
    return inv_mass[..., None] * pair, np.einsum('ebij,ebj->ebi', inv_inertia, torque)


def run(state, quiet_time, prev_xpos, prev_xquat, mass, inertia, force, torque, gravity, dt,
        joints, joint_id, beta, iterations, linear_threshold, angular_threshold, sleep_duration,
        fixed=False, kinematic=False, history=None) -> WakeSolveResult:
    """Advance one frame using mixed-joint step Joint objects and sleep-step thresholds.

    All bodies share one index space. state contains current prescribed poses
    and world twists; previous poses (same layout) only drive point wake tests.
    Only valid dynamic pairs relay wake. active selects valid connections with
    an awake dynamic end after the sleep decision, before numerical rejection.

    joint_id broadcasts to (env, joint); change it when redefining geometry.
    Keys include family (ball/hinge/slider = 0/1/2) and ordered endpoints.
    A break, first recovery of either end, or no response drops the seed.
    Repeated wake of already active ends retains it. Impulses are five native
    projection rows (zero padded), lower, upper, motor. Replay once at the
    current pose before the sweeps; only still active stops and feasible motor
    impulses survive. history_slot is -1 on cold starts.
    """
    if iterations < 1:
        raise ValueError('expected at least one sweep')
    xpos, xquat = state.xpos, state.xquat
    fixed, kinematic = (np.broadcast_to(mask, state.sleeping.shape) for mask in (fixed, kinematic))
    if fixed.dtype != bool or kinematic.dtype != bool:
        raise ValueError('expected boolean body masks')
    dynamic = (mass > 0) & ~fixed & ~kinematic
    key, valid, anchors = _connections(joints, joint_id, state.sleeping.shape, xpos.dtype)
    edges = key[..., 2:]
    env = np.arange(len(xpos))[:, None, None]
    movable = dynamic[env, edges]
    support = (kinematic & ~fixed)[env, edges]
    attached = valid & (support & movable[..., ::-1]).any(-1)
    flip = support[..., 1]
    pairs = np.where(flip[..., None], edges[..., ::-1], edges)
    points = np.where(flip[..., None, None], anchors[..., ::-1, :], anchors)
    decision = sleep_kinematic_wake.run(
        state._replace(sleeping=state.sleeping & dynamic, qvel=np.where(dynamic[..., None], state.qvel, 0)),
        np.where(dynamic, quiet_time, 0), np.stack((prev_xpos, xpos), axis=2), np.stack((prev_xquat, xquat), axis=2),
        pairs, points, attached, edges, valid & movable.all(-1),
        linear_threshold, angular_threshold, sleep_duration, dt)
    sleeping = dynamic & decision.state.sleeping
    awake = dynamic & ~sleeping
    active = valid & awake[env, edges].any(-1)
    continuing = active & ~decision.first_awake[env, edges].any(-1)
    slots, seed = _restore(key, continuing, history, xpos.dtype)
    speed = np.where(dynamic[..., None], decision.state.qvel, state.qvel)
    free = maximal_free_motion.run(xpos, xquat, speed[..., :3], speed[..., 3:], mass, inertia,
                                   force, torque, gravity, dt, fixed | sleeping, kinematic)
    step = np.broadcast_to(np.asarray(dt, dtype=xpos.dtype), (len(xpos),))
    linear, spin, impulse, responded = _sweep(xpos, xquat, free, joints, anchors, active, slots, seed,
                                             beta, step, iterations)
    direction, rate = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(direction, step[:, None] * rate)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    result = sleep_commit.SleepState(
        np.where(awake[..., None], xpos + step[:, None, None] * linear, xpos),
        np.where(awake[..., None], orientation, xquat), np.concatenate((linear, spin), axis=-1),
        np.where(dynamic[..., None], decision.state.qacc_warmstart, state.qacc_warmstart), sleeping)
    return WakeSolveResult(decision.source, decision.wake, decision.first_awake, active, ~responded,
                           slots, seed, impulse, result, np.where(dynamic, decision.quiet_time, 0),
                           History(key, responded, impulse.copy()), decision.flags)


def _connections(joints, joint_id, bodies, dtype):
    nenv, nbody = bodies
    shape = (nenv, len(joints))
    ids = np.broadcast_to(joint_id, shape)
    if ids.size and (ids.dtype.kind not in 'iu' or np.any(ids < 0)):
        raise ValueError('expected nonnegative integer joint IDs')
    key = np.empty((*shape, 4), np.int64)
    key[..., 0] = ids
    valid = np.empty(shape, bool)
    anchors = np.empty((*shape, 2, 3), dtype)
    for slot, joint in enumerate(joints):
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or ends.dtype.kind not in 'iu' or ends[0] == ends[1]
                or np.any((ends < 0) | (ends >= nbody)) or np.asarray(joint.valid).dtype != bool):
            raise ValueError('expected distinct in-range endpoints and boolean validity')
        key[:, slot, 1] = ('ball', 'hinge', 'slider').index(joint.kind)
        key[:, slot, 2:] = ends
        valid[:, slot] = joint.valid
        anchors[:, slot] = joint.local_anchor
        if np.any(valid[:, :slot] & valid[:, slot:slot + 1] & (key[:, :slot] == key[:, slot:slot + 1]).all(-1)):
            raise ValueError('duplicate live joint identity')

    return key, valid, anchors


def _sweep(xpos, xquat, free, joints, anchors, active, slots, seed, beta, step, iterations):
    """Round -1 probes row eligibility and commits only the matched warm start."""
    linear, spin = free.velocity, free.omega
    awake = free.inv_mass > 0
    impulse = np.zeros_like(seed)
    responded = np.zeros_like(active)

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, dtype=xpos.dtype), (len(xpos), *tail))

    for sweep in range(-1, iterations):
        for slot, joint in enumerate(joints):
            if sweep == -1 and not np.any(slots[:, slot] >= 0):
                continue
            ends = joint.body_id
            pose = xpos[:, ends], xquat[:, ends], anchors[:, slot]
            inverse = free.inv_inertia[:, ends], free.inv_mass[:, ends]
            current = linear[:, ends], spin[:, ends]
            axis = None
            if joint.kind == 'hinge':
                axes = field(joint.local_axis, 2, 3)
                project, geometry, axis = maximal_hinge.run, (axes,), axes[:, 0]
            elif joint.kind == 'slider':
                axis = field(joint.local_axis, 3)
                project, geometry = maximal_slider.run, (axis, field(joint.refquat, 4))
            else:
                project, geometry = maximal_ball_joint.run, ()
            block = project(*pose, *geometry, *current, *inverse, beta, step, active[:, slot])
            live = block.committed if joint.kind == 'slider' else ~block.no_response
            responded[:, slot] = live
            total = impulse[:, slot]
            if axis is not None:
                axis = _math.normalize(axis)
                axial = (*inverse, axis, joint.kind == 'hinge', joint.limits, joint.reference)
                limit = maximal_joint_limit.run(*pose, block.velocity, block.omega, *axial, beta, step,
                                                live, total[:, 5:7])
                motor = maximal_motor.run(*pose, limit.velocity, limit.omega, *axial, joint.target_speed,
                                          joint.max_force, step, live, total[:, 7])
            if sweep == -1:
                slots[~live, slot] = -1
                warm = seed[:, slot]
                warm[~live] = 0
                if axis is not None:
                    warm[:, 5:7] = np.where(limit.active, warm[:, 5:7], 0)
                    warm[:, 7] = np.clip(warm[:, 7], np.where(motor.active[:, 0], 0, -motor.budget),
                                         np.where(motor.active[:, 1], 0, motor.budget))
                else:
                    warm[:, 3:] = 0
                total[:] = warm
                move, turn = _replay(joint, pose, axis, block, inverse, warm)
                updated = current[0] + move, current[1] + turn
                live = live & (slots[:, slot] >= 0)
            else:
                total[:, :block.impulse.shape[1]] += block.impulse
                if axis is not None:
                    total[:, 5:7], total[:, 7] = limit.impulse, motor.impulse
                    updated = motor.velocity, motor.omega
                else:
                    updated = block.velocity, block.omega
            commit = (awake[:, ends] & live[:, None])[..., None]
            linear[:, ends] = np.where(commit, updated[0], current[0])
            spin[:, ends] = np.where(commit, updated[1], current[1])

    return linear, spin, impulse, responded
