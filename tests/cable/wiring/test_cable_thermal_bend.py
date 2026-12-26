"""Thermal bending switched on as a cable term: before the step its nodal force reaches the external force of
the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close, placed
from tests.cable.wiring.test_cable_extension_twist import node_rows
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added

BEND = dict(stiffness=(0.25, 0.125), expansion=0.015625)


def gradients(count=COUNT):
    """World temperature gradients across the sections (K/m), different at every node."""
    target, _ = cases.inputs(count, 0, None)
    grid = target['position'].shape[:-1]
    slots = np.arange(grid[-1], dtype=np.float32)[:, None]
    return np.broadcast_to(np.array([4, -2, 1], np.float32) * (1 + slots), (*grid, 3)).copy()


def dual_length(length):
    """Half of every segment that meets a node."""
    out = np.zeros((length.shape[0], length.shape[1] + 1), length.dtype)
    out[:, :-1] += length / 2
    out[:, 1:] += length / 2
    return out


@pytest.mark.simulator
def test_thermal_bend_term():
    gradient = gradients()
    sim, target, _ = heated(ops.Use('cable_thermal_bend', **BEND), state={'cable_temperature_gradient': gradient})
    material = added(sim, 'cable_material')['cable_material']
    bound = sim._data.controls.copy()
    twist, bend = ops.reference('cable_twist'), ops.reference('cable_thermal_bend')

    def call(group):
        position = group.nodes(target['position'])
        frames = twist(position, group.edges, group.segments(material), 0, 0, 0, 0, 0)
        axes = node_rows(np.stack((frames.director, frames.binormal), axis=-2))
        return bend(position, group.edges, axes, BEND['stiffness'],
                    dual_length(group.segments(target['reference_length'])), BEND['expansion'],
                    group.nodes(gradient), fixed=group.nodes(target['fixed']))

    force = placed(target, call, nodes=('node_force',))['node_force']
    assert np.any(force != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    equal(controls[..., 0], bound[..., 0])
