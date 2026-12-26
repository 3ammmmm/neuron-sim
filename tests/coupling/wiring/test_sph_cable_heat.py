"""sph_cable_heat on the joined sph-cable link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_sph_cable_exchange import EDGES, cable_side, joined

CONSTANTS = dict(edges=EDGES, heat_capacity=4., node_heat_capacity=2., smoothing_length=10., conductance=3.)


@pytest.mark.simulator
def test_sph_cable_heat():
    plain, heated = joined(), joined(ops.Use('sph_cable_heat', **CONSTANTS))
    plain.step()
    heated.step()
    fluid = plain.solver('sph').read('pos', 'temperature', 'mass', 'density', 'valid')
    grid = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    position, _, _, live, _ = cable_side(plain)
    expected = ops.reference('sph_cable_heat')(
        fluid['pos'], fluid['temperature'], 4., position, grid.reshape(len(grid), -1), 2., EDGES, 10., 3.,
        np.float32(cases.DT), mass=fluid['mass'], density=fluid['density'], valid=fluid['valid'], node_valid=live)
    assert np.any(expected.sample_heat != 0)
    close(heated.solver('sph').read('temperature')['temperature'], expected.temperature)
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.node_temperature.reshape(grid.shape))
