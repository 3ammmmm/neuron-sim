"""Distributed masses attached along the committed cable chains (``cable_attachment``, ``cable_attachment_cable``):
before the cable step the attachment tables move, the node masses of the coming step become the bare node masses
plus the attached ones, and the momentum the moving attachments bring or take is a nodal load of that step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, table, cable, rate, velocity_in, velocity_out):
    """``table`` (env, slot, 4) holds the attachment intervals of the previous step, ``[start, end,
    density_start, density_end]`` in the material coordinate ``arc``; ``cable`` (env, slot) the cable each slot
    is attached to (-1 none). The new table is ``table + dt * rate``, ``rate`` broadcast to (slot, 4);
    ``velocity_in`` and ``velocity_out`` (3,) or (slot, 3) are the world velocities of the mass that arrives and
    leaves. The bare node masses are the inverse of the ``inv_mass`` control of the bound frame (fixed and
    massless nodes are fixed); ``dt`` is the model timestep. Returns the new table (written as state), the
    node mass and attached mass per node, the support impulse on fixed nodes and the nodal load added to the
    coming step (the momentum change over ``dt``); the node mass replaces the ``inv_mass`` control of every
    free node for the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position, velocity = snapshot['position'], snapshot['velocity']
    dtype = position.dtype
    dt = _supports.timestep(sim)
    bound = _supports.controls(sim, snapshot)
    table = np.asarray(table)
    count = table.shape[1]
    current = (table + dt * _supports.per_row(rate, count, (4,), table.dtype)).astype(table.dtype)
    incoming, outgoing = (_supports.per_row(value, count, (3,), dtype) for value in (velocity_in, velocity_out))
    owner = np.rint(np.asarray(cable)).astype(np.intp)
    force = np.zeros_like(position)
    lumped = np.zeros(position.shape[:-1], dtype)
    attached = np.zeros_like(lumped)
    impulse = np.zeros_like(position)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        order = np.where(np.asarray(snapshot['reverse'])[group.env, group.cable][:, None], group.slots[:, ::-1],
                         group.slots)
        env, row = group.env[:, None], group.cable[:, None]
        mine = (owner[group.env] == row)[..., None]
        previous = np.where(mine, table[group.env], 0).astype(dtype)
        now = np.where(mine, current[group.env], 0).astype(dtype)
        weight = bound[env, row, order, 0]
        base = np.divide(1, weight, out=np.zeros_like(weight), where=weight > 0)
        fixed = snapshot['fixed'][env, row, order] | (weight <= 0)
        result = ops.run('cable_distributed_mass', snapshot['arc'][env, row, order], base, velocity[env, row, order],
                         previous, now, incoming, outgoing, fixed, device=device)
        free = ~fixed & (result.node_mass > 0)
        change = (result.velocity - velocity[env, row, order]) * (result.node_mass / dt)[..., None]
        force[env, row, order] = np.where(free[..., None], change, 0)
        lumped[env, row, order] = np.where(free, result.node_mass, 0)
        attached[env, row, order] = result.attached_mass
        impulse[env, row, order] = result.fixed_impulse
    solver.load(snapshot['node_id'], force=force, mass=lumped)
    return {'table': current, 'node_mass': lumped, 'attached_mass': attached, 'fixed_impulse': impulse,
            'node_force': force}
