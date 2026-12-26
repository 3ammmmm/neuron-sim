"""Fluid drag switched on as a cable term: its nodal force reaches the external force of the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import attached, close, placed

FLUID = dict(flow=(0.25, 0, -0.125), axial_drag=0.5, transverse_drag=2)


@pytest.mark.simulator
def test_drag_term():
    sim, target = attached(ops.Use('cable_drag', **FLUID))
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_drag')
    expected = placed(target, lambda group: reference(
        group.nodes(target['position']), group.nodes(target['velocity']), group.edges, FLUID['flow'],
        FLUID['axial_drag'], FLUID['transverse_drag']), nodes=('node_force',))['node_force']
    assert np.any(expected != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + expected)
    equal(controls[..., 0], bound[..., 0])
    equal(controls[..., 4:], bound[..., 4:])
