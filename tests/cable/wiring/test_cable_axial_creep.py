"""Creep selected as the axial law of the cable advance: the permanent extension and nodal loads of the step
match the operator on the restored state."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import advanced, chains, first_frame, loads

CREEP_RATE = 0.5


@pytest.mark.simulator
def test_axial_creep_law():
    target, controls, state, response = first_frame()
    got = advanced(target, controls, axial='creep', parameters={'cable_axial_creep': {'creep_rate': CREEP_RATE}})
    law = ops.reference('cable_axial_creep')
    crept = False
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        history = state.plastic_stretch[index][slots]
        want = law(state.position[index][None], edges, state.reference_length[index][slots], controls['stiffness'],
                   CREEP_RATE, history, cases.DT)
        crept |= bool(np.any(want.permanent_extension[0] != history))
        close(got['plastic_stretch'][index][slots], want.permanent_extension[0])
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    assert crept
