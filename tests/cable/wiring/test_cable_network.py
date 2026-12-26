"""The branch network selected in place of the full chain step of the cable advance: the nodal loads and the
predicted nodes of the step match the operator over the chain's segments on the restored state."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import advanced, chains, first_frame, loads


@pytest.mark.simulator
def test_network_chain_step():
    target, controls, state, response = first_frame()
    got = advanced(target, controls, chain='network')
    network = ops.reference('cable_network')
    for index, nodes, edges in chains(state):
        held = state.fixed[index] | (state.node_id[index] < 0)
        mass = np.where(held, 1, 1 / np.float32(controls['inv_mass'])).astype(np.float32)
        want = network(state.position[index][None], state.velocity[index][None], mass, edges,
                       state.reference_length[index][nodes[:-1]], controls['stiffness'], controls['damping'],
                       loads(controls, response, index), cases.DT, fixed=held)
        close(got['node_force'][index][nodes], want.node_force[0, nodes])
        close(got['predicted_position'][index][nodes], want.position[0, nodes])
