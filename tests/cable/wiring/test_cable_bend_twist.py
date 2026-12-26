"""Coupled bending and torsion as a cable query: strains, energies and couples of the committed chains match
the operator for the stored material directors."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import close, placed
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import TWIST, added

STIFFNESS = np.diag(np.array([0.5, 0.25, 0.125], np.float32))
REST = (0.0625, -0.03125, 0.015625)


@pytest.mark.simulator
def test_bend_twist_query():
    sim, target, _ = heated(ops.Use('cable_twist', **TWIST), state={})
    material = added(sim, 'cable_material')['cable_material']
    got = sim.query('cable_bend_twist', stiffness=STIFFNESS, rest_strain=REST)
    reference = ops.reference('cable_bend_twist')
    want = placed(target, lambda group: reference(
        group.nodes(target['position']), group.edges, group.segments(material), STIFFNESS, REST,
        group.nodes(target['fixed'])), nodes=('strain', 'energy', 'node_torque'), segments=('edge_torque',))
    assert np.any(want['node_torque'] != 0)
    for name, value in want.items():
        close(got[name], value)
