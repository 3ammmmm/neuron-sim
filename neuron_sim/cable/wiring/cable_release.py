"""Cable end bindings that break after sustained overload (``cable_connected``, ``cable_overload_time``): one
step of every binding on the committed chains before the cable step; the loads of the bindings that hold are
nodal loads of the coming step on the end nodes."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, connected, overload_time, binding_force, threshold, duration):
    """``binding_force`` (3,) is the support load on a bound cable end, ``threshold`` the axial tension of the
    end segment above which the binding is overloaded and ``duration`` the overload time that breaks it, each
    broadcast to (cable, end, ...), ends in material order. The end segments are the spring-dampers of the
    stiffness and damping controls of the bound frame around their reference length; ``dt`` is the model
    timestep. ``connected`` (nonzero: bound) and ``overload_time`` (env, cable, end) are the history of the
    previous step; ends of a cable without a live segment keep it. Returns the new history (written as
    state), the one-step release flag, the end segment tension and the binding load per end, and the nodal
    load added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    dtype = position.dtype
    ncable = position.shape[1]
    dt = _supports.timestep(sim)
    bound = _supports.controls(sim, snapshot)
    loads = _supports.per_end(binding_force, ncable, (3,), dtype)
    limits, holds = (_supports.per_end(value, ncable, (), dtype) for value in (threshold, duration))
    new_connected = np.array(connected, copy=True)
    new_time = np.array(overload_time, copy=True)
    released = np.zeros(np.shape(connected), bool)
    tension = np.zeros(np.shape(connected), dtype)
    applied = np.zeros((*np.shape(connected), 3), dtype)
    force = np.zeros_like(position)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        rows, count = len(group.env), len(group.edges)
        index = _supports.ends(group, snapshot)
        edge = np.minimum(index, count - 1)
        side = (index != 0).astype(np.intp)
        row = np.arange(rows)[:, None]
        state = np.zeros((rows, count, 2), bool)
        timer = np.zeros((rows, count, 2), dtype)
        limit = np.zeros_like(timer)
        hold = np.zeros_like(timer)
        prescribed = np.zeros((rows, count, 2, 3), dtype)
        state[row, edge, side] = np.asarray(connected)[group.env, group.cable] != 0
        timer[row, edge, side] = np.asarray(overload_time)[group.env, group.cable]
        limit[row, edge, side] = limits[group.cable]
        hold[row, edge, side] = holds[group.cable]
        prescribed[row, edge, side] = loads[group.cable]
        result = ops.run('cable_release', group.nodes(position), group.nodes(snapshot['velocity']),
                         group.nodes(bound[..., 0]), group.edges, group.segments(snapshot['reference_length']),
                         group.segments(bound[..., 8]), group.segments(bound[..., 9]), group.nodes(bound[..., 1:4]),
                         dt, prescribed, state, timer, limit, hold, fixed=group.nodes(snapshot['fixed']),
                         device=device)
        new_connected[group.env, group.cable] = result.connected[row, edge, side]
        new_time[group.env, group.cable] = result.overload_time[row, edge, side]
        released[group.env, group.cable] = result.released[row, edge, side]
        tension[group.env, group.cable] = result.tension[row, edge]
        held = result.binding_force[row, edge, side]
        applied[group.env, group.cable] = held
        force[group.env[:, None], group.cable[:, None], group.slots[row, index]] += held
    solver.load(snapshot['node_id'], force=force)
    return {'connected': new_connected, 'overload_time': new_time, 'released': released, 'tension': tension,
            'binding_force': applied, 'node_force': force}
