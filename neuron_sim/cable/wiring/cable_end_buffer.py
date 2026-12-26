"""Cable ends on guided spring-damper carriages with hard travel stops (``cable_buffer_displacement``,
``cable_buffer_speed``): one carriage step per buffered end before the cable step; the end node carries the
carriage mass and the support load of the coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, displacement, speed, ends, origin, axis, mass, stiffness, damping, lower, upper):
    """``ends`` (bool) marks the buffered cable ends; ``origin`` and ``axis`` (3,) and ``mass``, ``stiffness``,
    ``damping``, ``lower`` and ``upper`` broadcast to (cable, end, ...), ends in material order. The end
    segment of the committed chain pulls its carriage towards the next node with the segment's stiffness
    control beyond its reference length; ``dt`` is the model timestep. ``displacement`` and ``speed`` (env,
    cable, end) are the carriage states of the previous step. Returns the new carriage states (written as
    state), the carriage position, velocity, support reaction and stop flag per end, and the nodal load added
    to the coming step; the end node of a buffered end takes the carriage ``mass``."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    dtype = position.dtype
    ncable = position.shape[1]
    dt = _supports.timestep(sim)
    bound = _supports.controls(sim, snapshot)
    active = _supports.per_end(ends, ncable, (), bool)
    origin, axis = (_supports.per_end(value, ncable, (3,), dtype) for value in (origin, axis))
    mass, stiffness, damping, lower, upper = (_supports.per_end(value, ncable, (), dtype)
                                              for value in (mass, stiffness, damping, lower, upper))
    new_displacement = np.array(displacement, copy=True)
    new_speed = np.array(speed, copy=True)
    carriage = np.zeros((*np.shape(displacement), 3), dtype)
    moving = np.zeros_like(carriage)
    support = np.zeros_like(carriage)
    limit = np.zeros(np.shape(displacement), np.int8)
    force = np.zeros_like(position)
    lumped = np.zeros(position.shape[:-1], dtype)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        index = _supports.ends(group, snapshot)
        inner, segment = _supports.neighbours(index)
        rows, side = np.nonzero(active[group.cable])
        if not rows.size:
            continue
        env, cable = group.env[rows], group.cable[rows]
        other = _supports.pick(group.nodes(position), inner)[rows, side]
        rest = _supports.pick(group.segments(snapshot['reference_length']), segment)[rows, side]
        spring = _supports.pick(group.segments(bound[..., 8]), segment)[rows, side]
        result = ops.run('cable_end_buffer', origin[cable, side][None], axis[cable, side][None],
                         np.asarray(displacement)[env, cable, side][None], np.asarray(speed)[env, cable, side][None],
                         other[None], rest[None], spring[None], mass[cable, side][None], stiffness[cable, side][None],
                         damping[cable, side][None], lower[cable, side][None], upper[cable, side][None], dt,
                         device=device)
        new_displacement[env, cable, side] = result.displacement[0]
        new_speed[env, cable, side] = result.speed[0]
        carriage[env, cable, side] = result.position[0]
        moving[env, cable, side] = result.velocity[0]
        support[env, cable, side] = result.support_reaction[0]
        limit[env, cable, side] = result.limit[0]
        tip = group.slots[rows, index[rows, side]]
        force[env, cable, tip] += result.support_reaction[0]
        lumped[env, cable, tip] = mass[cable, side]
    solver.load(snapshot['node_id'], force=force, mass=lumped)
    return {'displacement': new_displacement, 'speed': new_speed, 'position': carriage, 'velocity': moving,
            'support_reaction': support, 'limit': limit, 'node_force': force}
