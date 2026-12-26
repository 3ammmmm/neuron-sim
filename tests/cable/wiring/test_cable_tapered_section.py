"""Tapered sections switched on as a cable term: the node mass replaces the inverse mass, the axial stiffness
of every segment replaces its stiffness control and the nodal force reaches the external force of the bound
frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import attached, close, placed

SECTION = dict(radius=(0.0625, 0.03125), density=8, young=(2048, 1024), edge_load=(0, 0.25, 0),
               endpoint_load=((0, 0, -0.125), (0.125, 0, 0)), acceleration=(0, 0, -9.75))


@pytest.mark.simulator
def test_tapered_section_term():
    from neuron_sim.cable.solver import chains

    sim, target = attached(ops.Use('cable_tapered_section', **SECTION))
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_tapered_section')
    expected = placed(target, lambda group: reference(
        group.nodes(target['position']), group.nodes(target['position']), group.edges, SECTION['radius'],
        SECTION['density'], SECTION['young'], SECTION['edge_load'], SECTION['endpoint_load'],
        SECTION['acceleration']), nodes=('node_force', 'node_mass'), segments=('stiffness',))
    mass = expected['node_mass']
    assert np.any(mass > 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + expected['node_force'])
    close(controls[..., 0], np.where(mass > 0, 1 / np.where(mass > 0, mass, 1), bound[..., 0]))
    segment = np.zeros(mass.shape, bool)
    for group in chains(target):
        group.place(segment, True, segment=True)
    assert np.any(segment)
    close(controls[..., 8], np.where(segment, expected['stiffness'], bound[..., 8]))
    equal(controls[..., 4:8], bound[..., 4:8])
    equal(controls[..., 9:], bound[..., 9:])
