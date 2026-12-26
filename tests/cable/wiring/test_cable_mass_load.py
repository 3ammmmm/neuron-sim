"""Lumped mass and distributed loads switched on as a cable term: the node mass replaces the inverse mass
and the nodal force reaches the external force of the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import attached, close, placed

LOADS = dict(density=0.5, edge_load=(0, 0, -0.25), endpoint_load=((0.125, 0, 0), (0, 0.125, 0)),
             acceleration=(0, 0, -9.75))


@pytest.mark.simulator
def test_mass_load_term():
    sim, target = attached(ops.Use('cable_mass_load', **LOADS))
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_mass_load')
    expected = placed(target, lambda group: reference(
        group.nodes(target['position']), group.nodes(target['position']), group.edges, LOADS['density'],
        LOADS['edge_load'], LOADS['endpoint_load'], LOADS['acceleration'], group.nodes(target['fixed'])),
        nodes=('node_force', 'node_mass'))
    mass = expected['node_mass']
    assert np.any(mass > 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + expected['node_force'])
    close(controls[..., 0], np.where(mass > 0, 1 / np.where(mass > 0, mass, 1), bound[..., 0]))
    equal(controls[..., 4:], bound[..., 4:])
