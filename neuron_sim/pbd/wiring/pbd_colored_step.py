"""Hard distance and area projections in static graph-color order as the mixed-mode PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import mixed_ports, nodes, on_device, stepped


def families(state, device):
    """The plan's distance and area rows as edge and face tables, edges first in the joint mask."""
    plan, data = state.plan, state.data
    return dict(endpoints=plan.endpoints('distance'), rest_length=on_device(device, data['distance_rest']),
                triangles=plan.endpoints('area'), rest_area=on_device(device, data['area_rest']),
                constraint_valid=np.concatenate((data['distance_valid'], data['area_valid']), axis=1))


def committed(state, result):
    """Commit a colored result: its multipliers split into the distance and area multipliers."""
    split = len(state.plan.distance)
    multiplier = {'distance': result.multiplier[:, :split], 'area': result.multiplier[:, split:]}
    return ports.commit(state, stepped(state, predicted_position=result.predicted_position,
                                       position=result.position, velocity=result.velocity,
                                       **mixed_ports(state, multiplier)))


def advance(state, rows, inputs, carried, device):
    """Run pbd_colored_step on the bound step state; returns the committed state and ``color_solved``.

    ``inputs`` holds ``colors`` (one per distance row, then one per area row) and ``iterations``.
    """
    result = ops.run('pbd_colored_step', device=device, **nodes(state, device), **families(state, device),
                     colors=np.asarray(inputs['colors']), iterations=inputs['iterations'])
    return committed(state, result), {'color_solved': result.solved}
