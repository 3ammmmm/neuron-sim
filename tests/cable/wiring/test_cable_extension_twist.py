"""Stretch-twist coupling switched on as a cable term: before the step its nodal force reaches the external
force of the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import close, placed
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added

COUPLED = dict(axial_stiffness=2.0, torsional_stiffness=0.5, coupling=0.25, rest_twist=0.125)


def node_rows(values):
    """Every node takes the director of the segment that leaves it, the last node that of the one that
    enters it."""
    return np.concatenate((values, values[:, -1:]), axis=1)


@pytest.mark.simulator
def test_extension_twist_term():
    sim, target, _ = heated(ops.Use('cable_extension_twist', **COUPLED), state={})
    material = added(sim, 'cable_material')['cable_material']
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_extension_twist')
    force = placed(target, lambda group: reference(
        group.nodes(target['position']), group.edges, node_rows(group.segments(material)),
        group.segments(target['reference_length']), COUPLED['axial_stiffness'], COUPLED['torsional_stiffness'],
        COUPLED['coupling'], COUPLED['rest_twist'], fixed=group.nodes(target['fixed'])),
        nodes=('node_force',))['node_force']
    assert np.any(force != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    equal(controls[..., 0], bound[..., 0])
