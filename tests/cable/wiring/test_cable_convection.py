"""Forced convection switched on as a cable term: the node temperatures after a step match the operator on
the committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import advanced, heated, temperature_after, temperatures

FLOW = dict(flow=(0.5, 0, -0.25), radius=0.05, ambient_temperature=280, heat_capacity=2, axial_transfer=1.5,
            transverse_transfer=6)


@pytest.mark.simulator
def test_convection_term():
    initial = temperatures()
    sim, _, _ = heated(ops.Use('cable_convection', **FLOW), state={'cable_node_temperature': initial})
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_convection')
    want = advanced(snapshot, initial, lambda group, nodes: reference(
        group.nodes(snapshot['position']), group.nodes(snapshot['velocity']), group.edges, FLOW['flow'],
        FLOW['radius'], nodes, FLOW['ambient_temperature'], FLOW['heat_capacity'], FLOW['axial_transfer'],
        FLOW['transverse_transfer'], cases.DT))
    assert np.any(want != initial)
    close(temperature_after(sim), want)
