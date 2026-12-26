"""Distance projection over a runtime edge set, greedily colored each step, as the PBD advance."""

from collections.abc import Mapping

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import nodes
from neuron_sim.pbd.wiring.pbd_dynamic_topology import committed, edges


def advance(state, rows, inputs, carried, device):
    """Run pbd_dynamic_coloring on the bound step state; returns the committed state and the edge history.

    The carried edge slots and history are those of pbd_dynamic_topology; ``inputs`` holds
    ``color_budget``. ``edge_count`` (nenv,) and ``edge_colors`` (nenv, C) are written when declared.
    """
    result = ops.run('pbd_dynamic_coloring', device=device, **nodes(state, device), **edges(state, carried, device),
                     color_budget=int(inputs['color_budget']))
    if isinstance(result, Mapping):
        history = (result['history_id'], result['history_endpoints'], result['multiplier'])
        moved = (result['predicted_position'], result['position'], result['velocity'])
        count, colors = result['count'], result['colors']
    else:
        history = result.history
        moved = (result.predicted_position, result.position, result.velocity)
        count, colors = result.count, result.colors
    output = committed(state, *moved)
    return output, dict(edge_history_id=history[0], edge_history_endpoints=history[1],
                        edge_history_multiplier=history[2], edge_count=count, edge_colors=colors)
