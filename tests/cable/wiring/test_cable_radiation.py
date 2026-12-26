"""Radiation switched on as a cable term: the node temperatures after a step match the operator on the
committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import advanced, heated, temperature_after, temperatures

ZONES = dict(radius=0.05, emissivity=0.5, radiation_temperature=(250, 350), visibility=(0.25, 0.5), heat_capacity=2)


@pytest.mark.simulator
def test_radiation_term():
    initial = temperatures()
    sim, _, _ = heated(ops.Use('cable_radiation', **ZONES), state={'cable_node_temperature': initial})
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_radiation')
    want = advanced(snapshot, initial, lambda group, nodes: reference(
        group.nodes(snapshot['position']), group.edges, ZONES['radius'], nodes, ZONES['emissivity'],
        ZONES['radiation_temperature'], ZONES['visibility'], ZONES['heat_capacity'], cases.DT))
    assert np.any(want != initial)
    close(temperature_after(sim), want)
