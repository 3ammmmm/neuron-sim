"""cloth_cable_heat on the joined cloth-cable link, against the operator on the state both topics just advanced to.

``joined`` attaches the cloth panel and the cable case together on the simulator; the other tests of the
cloth-cable link import it.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, cloth_options

CONSTANTS = dict(bindings=np.array([[0, 1, 2, 1, 2], [1, 0, 3, 3, 4]]),
                 weights=np.array([.25, .25, .5], np.float32), coordinate=np.float32(.25), length=.5,
                 conductivity=2., cloth_capacity=2., cable_capacity=3.)


def joined(*terms, cloth=(), cable=()):
    """The cloth panel (with ``cloth`` terms) and the cable case (with ``cable`` terms) attached together on the
    simulator and, with ``terms``, the joined cloth-cable link running them."""
    options = (cloth_options(*cloth, dt=cases.DT), cable_options(*cable))
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('cloth', 'cable'), terms=terms),)
    return cable_sim(*options)


@pytest.mark.simulator
def test_cloth_cable_heat():
    plain, heated = joined(), joined(ops.Use('cloth_cable_heat', **CONSTANTS))
    plain.step()
    heated.step()
    cloth = plain.solver('cloth').read('cloth_temperature')['cloth_temperature']
    grid = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    expected = ops.reference('cloth_cable_heat')(
        cloth, grid.reshape(NENV, -1), CONSTANTS['bindings'], CONSTANTS['weights'], CONSTANTS['coordinate'],
        CONSTANTS['length'], CONSTANTS['conductivity'], CONSTANTS['cloth_capacity'], CONSTANTS['cable_capacity'],
        np.float32(cases.DT))
    assert not np.array_equal(expected.cloth.temperature, cloth)
    close(heated.solver('cloth').read('cloth_temperature')['cloth_temperature'], expected.cloth.temperature)
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.cable.temperature.reshape(grid.shape))
