"""One maximal-coordinate sleep decision, solve boundary and history commit."""

import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.solver.sleep.sleep_step.static import BINDING as BINDING
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_bridge import reference as sleep_bridge
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit


def _support_wake(data, velocity, live, step, limit):
    """Point speed test; a shared support is never a graph edge."""
    env, slot = np.nonzero(data.enabled & live[:, None])
    support, body = data.attachments[env, slot].T
    if np.any((support < 0) | (support >= data.support_xpos.shape[1]) |
              (body < 0) | (body >= data.fixed.shape[1])):
        raise ValueError('enabled attachment endpoint out of range')
    anchors = data.local_anchor[env, slot]
    arm = _math.rotate(anchors[:, :1], data.support_xquat[env, support])
    position = data.support_xpos[env, support]
    delta = (position[:, 1] - position[:, 0]) + (arm[:, 1] - arm[:, 0])
    twist = velocity[env, body]
    offset = _math.rotate(anchors[:, 1], data.xquat[env, body])
    relative = twist[:, :3] + np.cross(twist[:, 3:], offset) - delta / step
    source = np.zeros_like(data.sleeping)
    np.logical_or.at(source, (env, body), np.hypot.reduce(relative, axis=1) > limit)
    return source


def run(model, data, *, decision=None, wake=None):
    """Advance by scalar model.dt using model linear/angular_threshold and sleep_duration.

    Body columns persist; only current valid edges define component identity.
    Support poses are previous/current, attachments index (support, body).
    qacc is fresh world linear/angular acceleration excluding the COM wrench.
    solver_seed is the pre-solve cache, not the acceleration committed at exit.
    Reset rows supply new pose/velocity and do not step. BAD_STATE holds the
    entire history and pending events. Other rows consume events exactly once.

    The keyword hooks default to the computation above. ``wake(data, velocity, live, dt)`` replaces
    the force wake test (any nonzero xfrc_applied) and ``decision(data, graph, dynamic, velocity,
    dt)`` replaces the island sleep decision (island_sleep_update); each returns its result (the
    (nenv, nbody) wake mask, or the decision's quiet_time, asleep and flags) and further fields of
    data to commit, which BAD_STATE rows keep unchanged.
    """
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
    for spec in FIELDS:
        value = getattr(data, spec.name)
        if value.dtype != kinds[spec.kind] or value.shape != (data.nenv, *field_shapes(spec, model)[0]):
            raise ValueError(f'invalid sleep field: {spec.name}')
    step, linear, angular, duration = np.asarray(
        [model.dt, model.linear_threshold, model.angular_threshold, model.sleep_duration], dtype=data.dtype)
    if not np.isfinite([step, linear, angular, duration]).all() or step <= 0 or min(linear, angular, duration) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')

    bad_bit = 1 << bit('BAD_STATE')
    live = ~data.reset & ((data.flags & bad_bit) == 0)
    dynamic = ~data.fixed
    velocity = np.where((dynamic & ~data.sleeping & live[:, None])[..., None], data.qvel, 0)
    source = _support_wake(data, velocity, live, step, linear)
    updates = {}
    if wake is None:
        source |= data.wake_request | (data.xfrc_applied != 0).any(axis=2)
    else:
        forced, fields = wake(data, velocity, live, step)
        source |= data.wake_request | forced
        updates.update(fields)
    graph = sleep_bridge.run(np.full_like(data.body_island, -1), dynamic, data.quiet_time,
                             data.sleeping, data.edges, data.valid & ((data.flags & bad_bit) == 0)[:, None],
                             source, reset=data.reset)
    if decision is None:
        decision = island_sleep_update.run(
            graph.body_island, dynamic & live[:, None], velocity[..., :3], velocity[..., 3:],
            linear, angular, duration, step, data.quiet_time, data.sleeping, graph.wake,
            data.edges[:, :0], data.valid[:, :0], data.flags)
    else:
        decision, fields = decision(data, graph, dynamic & live[:, None], velocity, step)
        updates.update(fields)

    held = (decision.flags & bad_bit) != 0
    advance = live[:, None] & ~held[:, None] & dynamic
    active = advance & ~decision.asleep
    wake = advance & graph.wake
    state = sleep_commit.SleepState(data.xpos, data.xquat, data.qvel, data.qacc_warmstart, data.sleeping)
    masks = dict(wake=wake, active=active, fixed=~advance, flags=decision.flags)
    seed = sleep_commit.solver_seed(state, **masks)
    result = sleep_commit.run(state, data.qacc, data.xfrc_applied, data.inv_mass, data.inv_inertia, step, **masks)
    frozen = advance & data.sleeping & decision.asleep
    reset = data.reset[:, None] & ~held[:, None] & dynamic
    warm = np.where(frozen[..., None], data.qacc_warmstart, result.qacc_warmstart)
    labels = np.where(held[:, None], data.body_island, graph.body_island)
    updates = {name: np.where(held.reshape(-1, *(1,) * (np.ndim(value) - 1)), getattr(data, name), value)
               for name, value in updates.items()}
    return data.replace(
        xpos=result.xpos, xquat=result.xquat, qvel=np.where(frozen[..., None], data.qvel, result.qvel),
        qacc_warmstart=np.where(reset[..., None], 0, warm), sleeping=result.sleeping & ~reset,
        quiet_time=np.where(held[:, None], data.quiet_time, decision.quiet_time), body_island=labels,
        flags=decision.flags, nisland=np.where(held, data.nisland, graph.nisland),
        wake_request=data.wake_request & held[:, None],
        xfrc_applied=np.where(held[:, None, None], data.xfrc_applied, 0),
        reset=data.reset & held, active=active, wake=wake, first_awake=active & data.sleeping, solver_seed=seed,
        **updates)
