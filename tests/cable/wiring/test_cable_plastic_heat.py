"""Plastic heat switched on as a cable term: the node temperatures and the committed plastic stretch after a
step match the operator on the committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import heated, temperature_after, temperatures

PLASTIC = dict(yield_tension=0.005, hardening=0.0625, heat_capacity=0.5, heat_fraction=0.9, expansion=0.001,
               reference_temperature=300)


@pytest.mark.simulator
def test_plastic_heat_term():
    from neuron_sim.cable.solver import chains

    initial = temperatures()
    sim, target, controls = heated(ops.Use('cable_plastic_heat', **PLASTIC), state={'cable_node_temperature': initial})
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_plastic_heat')
    temperature, stretch = initial.copy(), target['plastic_stretch'].copy()
    for group in chains(snapshot):
        if not len(group.edges):
            continue
        want = reference(group.nodes(snapshot['position']), group.edges, group.segments(snapshot['reference_length']),
                         controls['stiffness'], PLASTIC['yield_tension'], PLASTIC['hardening'],
                         group.segments(target['plastic_stretch']), group.nodes(initial), PLASTIC['heat_capacity'],
                         PLASTIC['heat_fraction'], PLASTIC['expansion'], PLASTIC['reference_temperature'], dt=cases.DT)
        group.place(temperature, want.temperature)
        group.place(stretch, want.plastic_stretch, segment=True)
    assert np.any(stretch != target['plastic_stretch'])
    close(temperature_after(sim), temperature)
    close(snapshot['plastic_stretch'], stretch)
