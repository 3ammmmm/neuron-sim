"""Binds the carried opening and damage of each interface pair, both sides on the one FEM mesh, to fem_open_interface_heat.

opening and damage give only the initial values of the term fields interface_opening and interface_damage;
both sides' temperature changes are added by node.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('temperature', 'interface_opening', 'interface_damage', writes=('temperature',))
def run(temperature, interface_opening, interface_damage, dt, nodes_a, weights_a, nodes_b, weights_b, capacity, area,
        resistance, cutoff, residual, opening, damage, device):
    del opening, damage
    side = ops.reference('fem_open_interface_heat', 'BoundHeatSide')
    side_a = side(np.asarray(nodes_a), weights_a, temperature, capacity)
    side_b = side(np.asarray(nodes_b), weights_b, temperature, capacity)
    result = ops.run('fem_open_interface_heat', side_a, side_b, interface_opening, interface_damage, area, resistance,
                     dt[:, 0], cutoff=cutoff, residual=residual, device=device)
    return {'temperature': temperature + (result.temperature_a - temperature) + (result.temperature_b - temperature)}
