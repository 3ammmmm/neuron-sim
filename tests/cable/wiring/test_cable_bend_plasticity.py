"""Bending plasticity selected as the bending law of the cable advance: the permanent curvature, the plastic
history and the nodal loads of the step match the operator on the restored state."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_anisotropic_bending import BEND, bent
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import chains, loads

PLASTIC = dict(yield_curvature=0.0625, hardening=0.015625)


@pytest.mark.simulator
def test_bend_plasticity_law():
    sim, controls, state, response, material = bent(bending='plastic', parameters={'cable_bend_plasticity': PLASTIC})
    solver = sim.solver('cable')
    got = solver.read()
    kept = solver.read('cable_plastic_curvature', 'cable_bend_history')
    law = ops.reference('cable_bend_plasticity')
    yielded = False
    for index, nodes, edges in chains(state):
        want = law(state.position[index][None], edges, material[index][nodes[:-1]][None], BEND,
                   PLASTIC['yield_curvature'], PLASTIC['hardening'], fixed=state.fixed[index][None])
        hinges = nodes[1:-1]
        yielded |= bool(np.any(want.yielded[0][hinges]))
        close(kept['cable_plastic_curvature'][index][hinges], want.plastic_curvature[0][hinges])
        close(kept['cable_bend_history'][index][hinges], want.history[0][hinges])
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    assert yielded
