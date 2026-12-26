"""Point attachments from prescribed supports to dynamic sleep islands."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap


class KinematicWake(NamedTuple):
    displacement: np.ndarray
    relative_velocity: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    quiet_time: np.ndarray
    state: sleep_commit.SleepState
    flags: np.ndarray


def run(state, quiet_time, xpos, xquat, attachments, local_anchor, enabled, edges, valid,
        linear_threshold, angular_threshold, sleep_duration, dt) -> KinematicWake:
    """Prepare dynamic state for the solve, without integrating or applying impulses.

    Support poses (env, support, 2, xyz or wxyz) are ordered previous/current.
    Each enabled (env, slot) attachment indexes (support, dynamic body), with
    local_anchor (env, slot, 2, 3) in the same order. Relative velocity is
    dynamic point minus support chord velocity in world axes. Disabled slots
    return zero diagnostics. Only dynamic edges (env, edge, 2) join islands.

    source is per attachment; wake includes all peers and mixed-state merges.
    first_awake marks frozen bodies resuming at rest. state.sleeping is the
    new freeze mask. Pass the returned state to sleep_commit for one advance.
    """
    nenv, nbody = state.sleeping.shape
    dtype = quiet_time.dtype
    if enabled.ndim != 2 or enabled.shape[0] != nenv or enabled.dtype != np.bool_:
        raise ValueError('expected boolean attachment mask (nenv, nslot)')
    if attachments.shape != enabled.shape + (2,) or attachments.dtype.kind not in 'iu':
        raise ValueError('expected integer support/body pairs')
    poses = (nenv, xpos.shape[1], 2)
    bodies = (nenv, nbody)
    fields = ((xpos, poses + (3,)), (xquat, poses + (4,)), (local_anchor, enabled.shape + (2, 3)),
              (quiet_time, bodies), (state.xpos, bodies + (3,)), (state.xquat, bodies + (4,)),
              (state.qvel, bodies + (6,)), (state.qacc_warmstart, bodies + (6,)))
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype or field.shape != shape for field, shape in fields
    ):
        raise ValueError('expected matching float32 or float64 poses, anchors and body state')
    step, limit = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,)) for value in (dt, linear_threshold))
    if np.any(~np.isfinite(step) | (step <= 0)):
        raise ValueError('expected positive finite dt')

    env, slot = np.nonzero(enabled)
    support, body = attachments[env, slot].T
    if np.any((support < 0) | (support >= poses[1]) | (body < 0) | (body >= nbody)):
        raise ValueError('enabled attachment endpoint out of range')
    anchors = local_anchor[env, slot]
    arm = _math.rotate(anchors[:, :1], xquat[env, support])
    position = xpos[env, support]
    delta = (position[:, 1] - position[:, 0]) + (arm[:, 1] - arm[:, 0])
    velocity = np.where(state.sleeping[..., None], 0, state.qvel)
    twist = velocity[env, body]
    offset = _math.rotate(anchors[:, 1], state.xquat[env, body])
    relative = twist[:, :3] + np.cross(twist[:, 3:], offset) - delta / step[env, None]
    displacement = np.zeros(enabled.shape + (3,), dtype)
    relative_velocity = np.zeros_like(displacement)
    displacement[env, slot] = delta
    relative_velocity[env, slot] = relative
    source = np.zeros_like(enabled)
    source[env, slot] = np.hypot.reduce(relative, axis=-1) > limit[env]

    direct = np.zeros(bodies, bool)
    np.logical_or.at(direct, (env, body), source[env, slot])
    labels = np.full(bodies, -1, np.int32)
    islands = sleep_island_remap.run(labels, quiet_time, state.sleeping, edges, valid, direct)
    dynamic = np.ones(bodies, bool)
    decision = island_sleep_update.run(
        islands.body_island, dynamic, velocity[..., :3], velocity[..., 3:], limit, angular_threshold,
        sleep_duration, step, quiet_time, state.sleeping, islands.wake, edges[:, :0], valid[:, :0])
    first = state.sleeping & ~decision.asleep
    seed = sleep_commit.solver_seed(state, islands.wake, ~decision.asleep, ~dynamic, decision.flags)
    frozen = decision.asleep & state.sleeping
    updated = sleep_commit.SleepState(state.xpos.copy(), state.xquat.copy(),
                                      np.where((decision.asleep ^ state.sleeping)[..., None], 0, state.qvel),
                                      np.where(frozen[..., None], state.qacc_warmstart, seed), decision.asleep)
    return KinematicWake(displacement, relative_velocity, source, islands.wake, first,
                         decision.quiet_time, updated, decision.flags)
