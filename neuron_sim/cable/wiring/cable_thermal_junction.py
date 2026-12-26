"""Implicit heat exchange between the ends of the committed cables and lumped junctions: one step of
``cable_node_temperature`` and ``cable_junction_temperature``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, junction_temperature, branches, node_capacity, junction_capacity, resistance):
    """``branches`` (branch, 3) holds cable, end (0 the first, 1 the last live node) and junction; in every
    environment a branch joins that node of the committed snapshot to the junction, and a cable without a
    live node leaves it disconnected. Node and junction capacities (J/K) and the branch ``resistance``
    broadcast as the operator takes them, over all node slots of an environment. Returns the new node and
    junction temperatures and the heat per branch. An environment with a NaN or Inf temperature keeps its
    temperatures and has no branch heat."""
    ids = sim.solver('cable').committed('node_id')['node_id']
    nenv, ncable, capacity = ids.shape
    table = np.asarray(branches)
    if table.ndim != 2 or table.shape[1] != 3 or table.dtype.kind not in 'iu':
        raise ValueError('cable_thermal_junction: expected integer branches of shape (branch, 3)')
    if table.size and ((table[:, 0] < 0).any() or (table[:, 0] >= ncable).any() or (table[:, 1] < 0).any()
                       or (table[:, 1] > 1).any()):
        raise ValueError('cable_thermal_junction: branch cable or end out of range')
    pairs = np.zeros((nenv, len(table), 2), np.int32)
    pairs[..., 1] = table[:, 2]
    connected = np.zeros((nenv, len(table)), bool)
    for env in range(nenv):
        for index, (cable, end, _) in enumerate(table):
            live = np.flatnonzero(ids[env, cable] >= 0)
            if live.size:
                pairs[env, index, 0] = cable * capacity + live[-1 if end else 0]
                connected[env, index] = True
    nodes = np.asarray(temperature).reshape(nenv, ncable * capacity)
    junctions = np.asarray(junction_temperature)
    # an environment whose temperatures diverged (NaN or Inf) passes through unchanged and exchanges nothing, so
    # it does not stop the batch; Sim.reset recovers it
    bad = ~(np.isfinite(nodes).all(axis=1) & np.isfinite(junctions).reshape(nenv, -1).all(axis=1))
    if bad.any():
        nodes, junctions = (np.where(bad.reshape(-1, *(1,) * (value.ndim - 1)), 0, value).astype(value.dtype)
                            for value in (nodes, junctions))
        connected[bad] = False
    result = ops.run('cable_thermal_junction', nodes, junctions, pairs, node_capacity, junction_capacity, resistance,
                     _thermal.timestep(sim), connected, device=device)
    new_nodes = result.temperature.reshape(temperature.shape).astype(temperature.dtype, copy=False)
    new_junctions = result.junction_temperature.astype(junction_temperature.dtype, copy=False)
    heat = result.branch_heat
    if bad.any():
        new_nodes, new_junctions, heat = (np.array(value, copy=True) for value in (new_nodes, new_junctions, heat))
        new_nodes[bad] = np.asarray(temperature)[bad]
        new_junctions[bad] = np.asarray(junction_temperature)[bad]
        heat[bad] = 0
    return {'temperature': new_nodes, 'junction_temperature': new_junctions, 'branch_heat': heat}
