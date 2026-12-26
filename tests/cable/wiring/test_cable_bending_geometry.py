"""Bending geometry as a cable query on the committed snapshot."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import attached, close, placed

SEGMENTS = ('edge_length', 'edge_valid', 'tangent')
NODES = ('angle', 'direction', 'direction_valid')


@pytest.mark.simulator
def test_bending_geometry_query():
    sim, _ = attached()
    sim.step()
    snapshot = sim.solver('cable').committed()
    got = sim.query('cable_bending_geometry')
    reference = ops.reference('cable_bending_geometry')
    expected = placed(snapshot, lambda group: reference(group.nodes(snapshot['position']), group.edges),
                      nodes=NODES, segments=SEGMENTS)
    assert got.keys() == expected.keys()
    assert np.any(expected['direction_valid'])
    for name, value in expected.items():
        assert got[name].shape == value.shape
        if value.dtype == bool:
            equal(got[name], value, err_msg=name)
        else:
            close(got[name], value)
