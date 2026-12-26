"""fem_cable_heat on the joined fem-cable link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_fem_attachment import fem_options
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.fem.core.test_fem_step_state import _case as fem_case

CONSTANTS = dict(owner=np.array([0, 1]), weights=np.array([[.25, .25, .25, .25], [.5, .25, .125, .125]], np.float32),
                 edges=np.array([[0, 1], [1, 2], [2, 3]]), segment=np.array([0, 2]),
                 fraction=np.array([.5, .25], np.float32), resistance=.5, fem_capacity=2., cable_capacity=3.)


def joined(*terms):
    """The FEM unit case and the cable case attached together on the simulator and, with ``terms``, the joined
    fem-cable link running them."""
    options = (fem_options(), cable_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('fem', 'cable'), terms=terms),)
    return cable_sim(*options)


@pytest.mark.simulator
def test_fem_cable_heat():
    plain, heated = joined(), joined(ops.Use('fem_cable_heat', **CONSTANTS))
    plain.step()
    heated.step()
    fem = plain.solver('fem').read('temperature')['temperature']
    grid = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    held = plain.solver('cable').committed()['node_id'].reshape(NENV, -1) < 0
    mesh, _ = fem_case(NENV)
    expected = ops.reference('fem_cable_heat')(
        mesh.tets, CONSTANTS['owner'], CONSTANTS['weights'], CONSTANTS['edges'], CONSTANTS['segment'],
        CONSTANTS['fraction'], .5, fem, 2., grid.reshape(NENV, -1), np.full(held.shape, 3, np.float32),
        np.float32(cases.DT), cable_fixed=held)
    close(heated.solver('fem').read('temperature')['temperature'], expected.fem_temperature)
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.cable_temperature.reshape(grid.shape))
