"""The implicit axial solve selected in place of the axial step of the cable advance: the nodal loads and the
integrated nodes of the step match the operator on the restored state."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import advanced, chains, first_frame, loads


@pytest.mark.simulator
def test_axial_implicit_advance():
    target, controls, state, response = first_frame()
    got = advanced(target, controls, axial='implicit', parameters={'cable_axial_implicit': {'iterations': 3}})
    solve = ops.reference('cable_axial_implicit')
    for index, nodes, edges in chains(state):
        fixed = state.fixed[index]
        weights = np.where(fixed, 0, controls['inv_mass']).astype(np.float32)
        want = solve(state.position[index][None], state.velocity[index][None], weights, edges,
                     state.reference_length[index][nodes[:-1]], controls['stiffness'], controls['damping'],
                     loads(controls, response, index), cases.DT, iterations=3, fixed=fixed)
        close(got['node_force'][index][nodes], want.node_force[0, nodes])
        close(got['predicted_position'][index][nodes], want.position[0, nodes])
