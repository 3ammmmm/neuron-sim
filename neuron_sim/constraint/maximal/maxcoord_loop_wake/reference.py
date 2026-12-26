"""Wake dynamic islands and solve their point joints simultaneously."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maxcoord_loop_wake.static import BINDING as BINDING
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap


class LoopWakeResult(NamedTuple):
    body_island: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    active: np.ndarray
    joint_active: np.ndarray
    impulse: np.ndarray
    qvel: np.ndarray
    qacc_warmstart: np.ndarray
    sleeping: np.ndarray
    quiet_time: np.ndarray
    previous_valid: np.ndarray
    flags: np.ndarray

    @property
    def velocity(self):
        return self.qvel[..., :3]

    @property
    def omega(self):
        return self.qvel[..., 3:]


def _response(free, pairs, arms, enabled, regularization):
    nenv, nbody = free.inv_mass.shape
    nrow = 3 * len(pairs)
    dtype = arms.dtype
    axes = np.eye(3, dtype=dtype)
    jac = np.zeros((nenv, len(pairs), 3, nbody, 6), dtype)
    slots = np.arange(len(pairs))
    for end, sign in enumerate((-1, 1)):
        block = np.empty((nenv, len(pairs), 3, 6), dtype)
        block[..., :3] = sign * axes
        block[..., 3:] = np.cross(arms[:, :, end, None], sign * axes)
        jac.swapaxes(2, 3)[:, slots, pairs[:, end]] = np.where(enabled[..., None, None], block, 0)
    jac = jac.reshape(nenv, nrow, nbody, 6)
    weighted = np.empty_like(jac)
    weighted[..., :3] = jac[..., :3] * free.inv_mass[:, None, :, None]
    weighted[..., 3:] = np.einsum('erbi,ebij->erbj', jac[..., 3:], free.inv_inertia)
    jac = jac.reshape(nenv, nrow, 6 * nbody)
    transpose = weighted.reshape(jac.shape).swapaxes(1, 2)
    matrix = jac @ transpose
    diagonal = np.arange(nrow)
    matrix[:, diagonal, diagonal] += np.where(enabled.repeat(3, axis=1), regularization[:, None], 1)
    lower, failed = _chol.factor(matrix)
    if failed.any():
        raise ValueError('loop response not positive definite at supplied regularization')
    speed = np.concatenate((free.velocity, free.omega), axis=-1).reshape(nenv, 6 * nbody, 1)
    impulse = _chol.solve(lower, -(jac @ speed))
    return impulse.reshape(nenv, len(pairs), 3), (speed + transpose @ impulse).reshape(nenv, nbody, 6)


def run(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, mass, inertia, force, torque,
        body_id, local_anchor, valid, previous_valid, dt, regularization, linear_threshold,
        angular_threshold, sleep_duration, fixed=False, kinematic=False) -> LoopWakeResult:
    """One velocity solve, no pose advance. Body state follows sleep_commit.

    Static body_id (joint, 2) indexes distinct endpoints. Local anchors end
    in (joint, 2, 3); valid and previous_valid broadcast to (env, joint).
    Nonzero COM loads, either edge transition and prescribed point motion
    wake dynamic endpoints. Fixed, zero-mass and kinematic bodies supply
    world twists but never relay wake. Pass previous_valid output forward.

    Impulse acts on end 1: v_point1 - v_point0 + regularization * impulse
    vanishes after the solve. Positive per-env regularization permits cycles
    and duplicate rows. Warmstart is the pre-solve seed, not an acceleration
    inferred from impulses. Sleeping islands retain their stored history.
    """
    nenv, nbody = sleeping.shape
    dtype = xpos.dtype
    if qvel.shape != (nenv, nbody, 6) or qacc_warmstart.shape != qvel.shape or qacc_warmstart.dtype != dtype:
        raise ValueError('expected matching six-vector body state')
    pairs = np.asarray(body_id)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or np.any((pairs < 0) | (pairs >= nbody)) or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError('expected distinct in-range integer body pairs')
    shape = (nenv, len(pairs))
    valid, previous_valid = (np.broadcast_to(mask, shape) for mask in (valid, previous_valid))
    fixed, kinematic = (np.broadcast_to(mask, sleeping.shape) for mask in (fixed, kinematic))
    if any(mask.dtype != np.bool_ for mask in (valid, previous_valid, sleeping, fixed, kinematic)):
        raise ValueError('expected boolean masks')
    anchors = np.broadcast_to(np.asarray(local_anchor, dtype=dtype), shape + (2, 3))
    regularization, limit = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,))
                             for value in (regularization, linear_threshold))
    if np.any(~np.isfinite(regularization) | (regularization <= 0)):
        raise ValueError('expected positive finite regularization')
    dynamic = (mass > 0) & ~fixed & ~kinematic
    ends = dynamic[:, pairs]
    speed = np.where((dynamic & sleeping)[..., None], 0, qvel)
    arms = _math.rotate(np.where(valid[..., None, None], anchors, 0), xquat[:, pairs])
    point = speed[:, pairs, :3] + np.cross(speed[:, pairs, 3:], arms)
    relative = np.hypot.reduce(point[:, :, 1] - point[:, :, 0], axis=-1)
    support = valid & (ends[..., 0] ^ ends[..., 1]) & (relative > limit[:, None])
    source = (force != 0).any(axis=-1) | (torque != 0).any(axis=-1)
    changes = support | (valid ^ previous_valid)
    for end in range(2):
        np.logical_or.at(source, (slice(None), pairs[:, end]), changes)
    edges = np.broadcast_to(pairs, shape + (2,))
    islands = sleep_island_remap.run(np.full(sleeping.shape, -1, np.int32), quiet_time, sleeping,
                                     edges, valid & ends.all(axis=-1), source & dynamic)
    labels = np.where(dynamic, islands.body_island, -1)
    decision = island_sleep_update.run(labels, dynamic, speed[..., :3], speed[..., 3:], linear_threshold,
                                       angular_threshold, sleep_duration, dt, quiet_time, sleeping,
                                       islands.wake, edges[:, :0], valid[:, :0])
    active = dynamic & ~decision.asleep
    enabled = valid & active[:, pairs].any(axis=-1)
    free = maximal_free_motion.run(xpos, xquat, speed[..., :3], speed[..., 3:], mass, inertia, force, torque,
                                   0, dt, fixed | ~active, kinematic)
    impulse, updated = _response(free, pairs, arms, enabled, regularization)
    state = sleep_commit.SleepState(xpos, xquat, qvel, qacc_warmstart, sleeping)
    seed = sleep_commit.solver_seed(state, islands.wake, active, ~dynamic, decision.flags)
    retain = ~dynamic | (sleeping & decision.asleep)
    return LoopWakeResult(labels, islands.wake, active & sleeping, active, enabled, impulse,
                          np.where(retain[..., None], qvel, np.where(active[..., None], updated, 0)),
                          np.where(retain[..., None], qacc_warmstart, seed),
                          np.where(dynamic, decision.asleep, sleeping),
                          np.where(retain, quiet_time, decision.quiet_time),
                          valid.copy(), decision.flags)
