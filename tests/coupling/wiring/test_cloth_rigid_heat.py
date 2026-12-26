"""cloth_rigid_heat switched on in the cloth-rigid link, against the reference on the same state."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import DT, _case, _start
from tests.coupling.wiring.test_cable_rigid_heat import build, temperatures


@pytest.mark.simulator
def test_cloth_rigid_heat():
    mesh, frames = _case(3, True)
    snapshot = frames[0][0]
    nodes = snapshot.position.shape[1]
    constants = dict(capacity=1.5, body_capacity=3., bindings=np.array([[*snapshot.faces[0, 0], 1]]), weight=.5,
                     resistance=2.)
    temperature = dict(cloth=temperatures(3, nodes, 300), body=temperatures(3, 3, 330))
    start = partial(_start, 'reference', mesh, frames[0])
    plain = build(cloth_rigid_step, ('cloth', 'rigid'), start, temperature=temperature)
    heated = build(cloth_rigid_step, ('cloth', 'rigid'), start, temperature=temperature,
                   terms=(ops.Use('cloth_rigid_heat', **constants),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('cloth_position', 'temperature_cloth', 'temperature_body')
    expected = ops.reference('cloth_rigid_heat')(
        before['cloth_position'], before['temperature_cloth'], body_temperature=before['temperature_body'],
        dt=np.float32(DT), **constants)
    actual = heated.solver('coupling').read('temperature_cloth', 'temperature_body')
    assert_array_equal(actual['temperature_cloth'], expected.temperature)
    assert_array_equal(actual['temperature_body'], expected.body_temperature)


@pytest.mark.parametrize('field', ['position', 'temperature', 'body_temperature'])
def test_diverged_row_keeps_its_temperatures(field):
    """A NaN in environment 1 (a cloth position or temperature, or a body temperature) neither stops the batch nor
    exchanges: the cloth and body temperatures of that row stay as they were, and environments 0 and 2 exchange as
    the reference gives on the clean state."""
    from types import SimpleNamespace

    from neuron_sim.coupling.wiring import cloth_rigid_heat as wiring

    nenv = 3
    position = np.broadcast_to(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32),
                               (nenv, 4, 3)).copy()
    state = dict(position=position, temperature=temperatures(nenv, 4, 300),
                 body_temperature=temperatures(nenv, 3, 330))
    constants = dict(capacity=1.5, body_capacity=3., bindings=np.array([[0, 1, 2, 1]]), weight=.5, resistance=2.)
    expected = ops.reference('cloth_rigid_heat')(state['position'], state['temperature'],
                                                 body_temperature=state['body_temperature'], dt=np.float32(DT),
                                                 **constants)
    poisoned = {name: value.copy() for name, value in state.items()}
    poisoned[field][1, 0] = np.nan
    result = wiring.entry(**poisoned, opt=SimpleNamespace(timestep=DT), device='reference', **constants)
    for name, key, value in (('temperature_cloth', 'temperature', expected.temperature),
                             ('temperature_body', 'body_temperature', expected.body_temperature)):
        assert_array_equal(result[name][[0, 2]], value[[0, 2]], err_msg=name)
        assert_array_equal(result[name][1], poisoned[key][1], err_msg=name)
    assert not np.array_equal(expected.temperature[1], state['temperature'][1])
