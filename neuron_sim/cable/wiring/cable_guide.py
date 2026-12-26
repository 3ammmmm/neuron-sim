"""Frictionless point guides with a unilateral length limit on the committed cable chains: the guide loads are
added to the nodal loads of the coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, guides, guide_position, guide_velocity, target_length, stiffness, damping, target_rate):
    """``guides`` (guide, 3) gives the cable and the two live nodes (local indices along the chain in slot order;
    negative ones count from the end) whose path runs through each guide; ``guide_position`` and
    ``guide_velocity`` broadcast to (guide, 3) in world coordinates, ``target_length``, ``stiffness``,
    ``damping`` and ``target_rate`` to (guide,). A guide whose cable has no live chain with those nodes is
    idle. Returns the tension, extension and the cable load on each guide (env, guide, ...) and the nodal load
    added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position, velocity = snapshot['position'], snapshot['velocity']
    dtype = position.dtype
    table = np.asarray(guides, np.intp).reshape(-1, 3)
    count = len(table)
    place, speed = (_supports.per_row(value, count, (3,), dtype) for value in (guide_position, guide_velocity))
    target_length, stiffness, damping, target_rate = (
        _supports.per_row(value, count, (), dtype) for value in (target_length, stiffness, damping, target_rate))
    tension = np.zeros((len(position), count), dtype)
    extension = np.zeros_like(tension)
    load = np.zeros((len(position), count, 3), dtype)
    force = np.zeros_like(position)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        size = group.slots.shape[1]
        for cable in np.unique(group.cable):
            rows = np.flatnonzero(group.cable == cable)
            members = np.array([index for index, (owner, first, last) in enumerate(table)
                                if owner == cable and _supports.local((first, last), size)[1]], np.intp)
            if not members.size:
                continue
            edges = _supports.local(table[members, 1:], size)[0].astype(np.int32)
            env = group.env[rows]
            shape = (len(rows), len(members), 3)
            result = ops.run('cable_guide', group.nodes(position)[rows], group.nodes(velocity)[rows], edges,
                             np.ascontiguousarray(np.broadcast_to(place[members], shape)),
                             np.ascontiguousarray(np.broadcast_to(speed[members], shape)),
                             np.arange(len(members), dtype=np.int32), len(members), target_length[members],
                             stiffness[members], damping[members], target_rate[members], device=device)
            tension[env[:, None], members] = result.tension
            extension[env[:, None], members] = result.extension
            load[env[:, None], members] = result.guide_force
            force[env[:, None], cable, group.slots[rows]] += result.node_force
    solver.load(snapshot['node_id'], force=force)
    return {'tension': tension, 'extension': extension, 'guide_force': load, 'node_force': force}
