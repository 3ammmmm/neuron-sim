"""Viscous hinge heat switched on as a cable term: before the step its hinge loads reach the external force of
the bound frame and the node temperatures advance on the frame's pose."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close, placed
from tests.cable.wiring.test_cable_heat import advanced, heated, temperature_after, temperatures

HINGES = dict(damping=0.25, heat_capacity=0.5)


@pytest.mark.simulator
def test_bending_heat_term():
    initial = temperatures()
    sim, target, _ = heated(ops.Use('cable_bending_heat', **HINGES), state={'cable_node_temperature': initial})
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_bending_heat')

    def hinges(group, nodes):
        return reference(group.nodes(target['position']), group.nodes(target['velocity']), group.edges,
                         HINGES['damping'], HINGES['heat_capacity'], nodes, cases.DT, group.nodes(target['fixed']))

    force = placed(target, lambda group: hinges(group, group.nodes(initial)), nodes=('node_force',))['node_force']
    want = advanced(target, initial, hinges)
    assert np.any(force != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    equal(controls[..., 0], bound[..., 0])
    close(temperature_after(sim), want)
