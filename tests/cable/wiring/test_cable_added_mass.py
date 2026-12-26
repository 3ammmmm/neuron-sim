"""Added mass selected as the node integration of the cable advance: the predicted nodes of the step match
the operator on the loads of the default axial step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import advanced, chains, first_frame, loads

FLUID = dict(fluid_density=1.0, area=0.25, immersion=0.5, fluid_acceleration=(0.0, 0.0, -0.25))


@pytest.mark.simulator
def test_added_mass_node_step():
    target, controls, state, response = first_frame()
    got = advanced(target, controls, node_step='added_mass', parameters={'cable_added_mass': FLUID})
    full_step, integrate = ops.reference('cable_full_step'), ops.reference('cable_added_mass')
    for index, nodes, edges in chains(state):
        fixed = state.fixed[index]
        live = state.node_id[index] >= 0
        weights = np.where(fixed, 0, controls['inv_mass']).astype(np.float32)
        position, velocity = state.position[index][None], state.velocity[index][None]
        axial = full_step(position, velocity, weights, edges, state.reference_length[index][nodes[:-1]],
                          controls['stiffness'], controls['damping'], cases.POSE, 0, loads(controls, response, index),
                          cases.DT, node_valid=live, fixed=fixed)
        held = fixed | ~live | (weights <= 0)
        mass = np.where(held, 1, 1 / np.where(held, 1, weights)).astype(np.float32)
        want = integrate(position, velocity, edges, mass, axial.node_force, FLUID['fluid_acceleration'],
                         FLUID['fluid_density'], FLUID['area'], FLUID['immersion'], cases.DT, fixed=held)
        assert np.any(want.added_mass != 0)
        close(got['node_force'][index][nodes], axial.node_force[0, nodes])
        close(got['predicted_position'][index][nodes], want.position[0, nodes])
