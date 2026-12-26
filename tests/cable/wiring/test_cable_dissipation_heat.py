"""Damping heat switched on as a cable term: the node temperatures after a step match the operator on the
committed snapshot with the stiffness and damping controls."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import advanced, heated, temperature_after, temperatures

DAMPING = dict(expansion=0.001, reference_temperature=300, heat_capacity=0.5)


@pytest.mark.simulator
def test_dissipation_heat_term():
    initial = temperatures()
    sim, _, controls = heated(ops.Use('cable_dissipation_heat', **DAMPING), state={'cable_node_temperature': initial})
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_dissipation_heat')
    want = advanced(snapshot, initial, lambda group, nodes: reference(
        group.nodes(snapshot['position']), group.nodes(snapshot['velocity']), group.edges,
        group.segments(snapshot['reference_length']), controls['stiffness'], controls['damping'],
        DAMPING['expansion'], nodes, DAMPING['reference_temperature'], DAMPING['heat_capacity'], cases.DT,
        group.nodes(snapshot['fixed'])))
    assert np.any(want != initial)
    close(temperature_after(sim), want)
