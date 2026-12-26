"""A pulley with rotor inertia between two cable ends of the committed snapshot, one per environment
(``cable_pulley_angle``, ``cable_pulley_speed``, ``cable_pulley_length``): one rotor step before the cable step;
the span tensions are nodal loads of the coming step on the two end nodes."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, angle, angular_velocity, length, ends, center, center_velocity, guide_offset, radius, inertia,
        drive_torque, min_length, max_length):
    """``ends`` (side, 2) gives the cable and its end (0 first, 1 last live node in material order) that hangs on
    side 0 and side 1 of the pulley. The hub ``center`` (3,) moves with ``center_velocity`` (3,) during the step
    and returns to ``center`` at the next; ``guide_offset`` broadcasts to (side, 3); ``radius``, ``inertia``,
    ``drive_torque`` are scalars, ``min_length`` (None: 0) and ``max_length`` (None: unbounded) broadcast to
    (side,). The end nodes take their committed state, the inverse mass and external force of the bound frame (a
    fixed node is locked); ``dt`` is the model timestep. ``angle``, ``angular_velocity`` (env,) and the span
    ``length`` (env, side) are the rotor state of the previous step; an environment without both ends keeps it. Returns
    the new rotor state (written as state), the span tensions, the hub support reaction and the nodal load
    added to the coming step (each span's tension pulls its end node towards its guide)."""
    min_length = 0. if min_length is None else min_length
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position, velocity = snapshot['position'], snapshot['velocity']
    dtype = position.dtype
    sides = np.asarray(ends, np.intp).reshape(2, 2)
    dt = _supports.timestep(sim)
    bound = _supports.controls(sim, snapshot)
    tip = np.full((len(position), 2), -1, np.intp)
    for group in solver.chains(snapshot):
        index = _supports.ends(group, snapshot)
        for side, (cable, end) in enumerate(sides):
            rows = np.flatnonzero(group.cable == cable)
            tip[group.env[rows], side] = group.slots[rows, index[rows, end]]
    new_angle, new_speed, new_length = (np.array(value, copy=True) for value in (angle, angular_velocity, length))
    tension = np.zeros(np.shape(length), dtype)
    support = np.zeros((len(position), 3), dtype)
    force = np.zeros_like(position)
    envs = np.flatnonzero((tip >= 0).all(axis=1))
    if envs.size:
        env, cable, slot = envs[:, None], sides[None, :, 0], tip[envs]
        weights = np.where(snapshot['fixed'][env, cable, slot], 0, bound[env, cable, slot, 0]).astype(dtype)
        offset = np.broadcast_to(np.asarray(guide_offset, dtype), (len(envs), 2, 3))
        result = ops.run('cable_dynamic_pulley', position[env, cable, slot], velocity[env, cable, slot], weights,
                         center, center_velocity, np.asarray(length)[envs].astype(dtype), radius, inertia,
                         np.asarray(angle)[envs].astype(dtype), np.asarray(angular_velocity)[envs].astype(dtype),
                         drive_torque, dt, min_length, max_length, bound[env, cable, slot, 1:4].astype(dtype), offset,
                         device=device)
        new_angle[envs] = result.angle
        new_speed[envs] = result.angular_velocity
        new_length[envs] = result.length
        tension[envs] = result.tension
        support[envs] = result.support_reaction
        span = result.center[:, None] + offset - result.position
        distance = np.linalg.norm(span, axis=-1, keepdims=True)
        direction = np.divide(span, distance, out=np.zeros_like(span), where=distance > 0)
        np.add.at(force, (np.broadcast_to(env, slot.shape), np.broadcast_to(cable, slot.shape), slot),
                  result.tension[..., None] * direction)
    solver.load(snapshot['node_id'], force=force)
    return {'angle': new_angle, 'angular_velocity': new_speed, 'length': new_length, 'tension': tension,
            'support_reaction': support, 'node_force': force}
