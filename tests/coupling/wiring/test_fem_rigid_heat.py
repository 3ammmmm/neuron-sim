"""fem_rigid_heat switched on in the fem-rigid link, against the reference on the same state."""

from functools import partial

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.fem_rigid import fem_rigid_step
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import DT, _scene
from tests.coupling.wiring.test_cable_rigid_heat import build, temperatures

CONSTANTS = dict(nodal_capacity=2., body_capacity=4., face_id=np.array([0]),
                 weights=np.array([[.25, .25, .5]], np.float32), body_id=np.array([1]), resistance=.5)


def test_fem_rigid_heat():
    temperature = dict(body=temperatures(3, 2, 340))
    start = partial(_scene, 3, 'reference', False, (0, 1))
    plain, mesh, _, _ = build(fem_rigid_step, ('fem', 'rigid'), start, temperature=temperature)
    heated, _, _, _ = build(fem_rigid_step, ('fem', 'rigid'), start, temperature=temperature,
                            terms=(ops.Use('fem_rigid_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('position', 'temperature', 'temperature_body')
    expected = ops.reference('fem_rigid_heat')(
        mesh.reference, mesh.tets, before['position'], before['temperature'],
        body_temperature=before['temperature_body'], dt=DT, **CONSTANTS)
    actual = heated.solver('coupling').read('temperature', 'temperature_body')
    assert_array_equal(actual['temperature'], expected.temperature)
    assert_array_equal(actual['temperature_body'], expected.body_temperature)
