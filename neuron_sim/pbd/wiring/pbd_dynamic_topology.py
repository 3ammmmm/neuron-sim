"""Warm-started compliant distance projection over a runtime edge set, as the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import nodes, on_device, stepped

EDGES = ('edge_endpoints', 'edge_id', 'edge_rest', 'edge_compliance', 'edge_valid')
HISTORY = ('edge_history_id', 'edge_history_endpoints', 'edge_history_multiplier')


def edges(state, carried, device):
    """The carried runtime edge slots and the previous edge history, as the operator takes them.

    Mode ``distance`` projects rigidly (zero compliance); mode ``compliant`` uses ``edge_compliance``.
    """
    dtype = state.data['position'].dtype
    compliance = np.asarray(carried['edge_compliance'], dtype)
    if state.plan.mode != 'compliant':
        compliance = np.zeros_like(compliance)
    previous = (np.asarray(carried['edge_history_id'], np.int64),
                np.asarray(carried['edge_history_endpoints'], np.int64),
                on_device(device, np.asarray(carried['edge_history_multiplier'], dtype)))
    return dict(rest_length=on_device(device, np.asarray(carried['edge_rest'], dtype)),
                compliance=on_device(device, compliance),
                endpoints=np.asarray(carried['edge_endpoints'], np.int64),
                edge_id=np.asarray(carried['edge_id'], np.int64),
                constraint_valid=np.asarray(carried['edge_valid'], bool),
                iterations=state.plan.iterations, previous=previous)


def committed(state, predicted_position, position, velocity):
    """Commit a runtime-edge result; the plan has no distance rows, so a compliant step records none."""
    fields = {'multiplier': np.zeros_like(state.data['distance_rest'])} if state.plan.mode == 'compliant' else {}
    return ports.commit(state, stepped(state, predicted_position=predicted_position, position=position,
                                       velocity=velocity, **fields))


def advance(state, rows, inputs, carried, device):
    """Run pbd_dynamic_topology on the bound step state; returns the committed state and the edge history.

    The carried ``edge_*`` slots (nenv, C) are the edge set of this step; ``edge_history_*``
    (nenv, C) the history of the previous step, ids -1 for none. ``edge_count`` (nenv,),
    ``edge_offsets`` (nenv, nnode + 1) and ``edge_incident`` (nenv, 2C) are written when declared.
    """
    result = ops.run('pbd_dynamic_topology', device=device, **nodes(state, device), **edges(state, carried, device))
    history = result.history
    output = committed(state, result.predicted_position, result.position, result.velocity)
    return output, dict(edge_history_id=history.edge_id, edge_history_endpoints=history.endpoints,
                        edge_history_multiplier=history.multiplier, edge_count=result.count,
                        edge_offsets=result.node_offsets, edge_incident=result.incident_edges)
