"""pbd_rigid_heat switched on in the pbd-rigid link, against the reference on the same state.

The scene's own node and body slots give the bindings; the link's body 1 is model body 1.
"""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import STEP, _start
from tests.coupling.wiring.test_cable_rigid_heat import build, temperatures

CONSTANTS = dict(capacity=1.5, body_capacity=4., body_fixed=False, resistance=.5)


def _pair(device):
    """The same pbd-rigid start without and with pbd_rigid_heat, and the link's body inputs."""
    temperature = dict(pbd=temperatures(3, 4, 300), body=temperatures(3, 2, 360))
    start = partial(_start, device, 3, False, 2)
    plain, _, body = build(pbd_rigid_step, ('pbd', 'rigid'), start, temperature=temperature)
    heated, _, _ = build(pbd_rigid_step, ('pbd', 'rigid'), start, temperature=temperature,
                         terms=(ops.Use('pbd_rigid_heat', **CONSTANTS),))
    return plain, heated, body


def _expected(plain, body):
    """The temperatures of ``plain`` after its step, and the reference exchange on them."""
    key = pbd_rigid_step._key
    before = plain.solver('coupling').read('temperature_pbd', 'temperature_body', 'valid', 'fixed', key('weights'),
                                           key('constraint_valid'), key('body_valid'))
    nodes, bodies = before['temperature_pbd'], before['temperature_body']
    body_valid = np.zeros(bodies.shape, bool)
    body_valid[:, 1] = before[key('body_valid')][:, 0]
    expected = ops.reference('pbd_rigid_heat')(
        STEP, nodes, np.full(nodes.shape, 1.5, np.float32), before['fixed'], before['valid'], bodies,
        np.full(bodies.shape, 4., np.float32), np.zeros(bodies.shape, bool), body_valid, body['bindings'][:2],
        before[key('weights')], np.array([1])[body['body_id'][:2]],
        np.full(before[key('constraint_valid')].shape, .5, np.float32), before[key('constraint_valid')])
    return before, expected


def test_pbd_rigid_heat():
    plain, heated, body = _pair('reference')
    plain.step()
    heated.step()
    _, expected = _expected(plain, body)
    actual = heated.solver('coupling').read('temperature_pbd', 'temperature_body')
    assert_array_equal(actual['temperature_pbd'], expected.temperature)
    assert_array_equal(actual['temperature_body'], expected.body_temperature)


@pytest.mark.parametrize('field', ['temperature_pbd', 'temperature_body'])
@pytest.mark.parametrize('device', ['reference', pytest.param('simulator', marks=pytest.mark.simulator)])
def test_diverged_row_keeps_its_temperatures(device, field):
    """A NaN in every PBD or body temperature of environment 1 neither stops the batch nor exchanges: the PBD and
    body temperatures of that row stay as they were, and environments 0 and 2 exchange as the reference gives on
    the clean state."""
    from neuron_sim.runtime import attach

    plain, heated, body = _pair(device)
    poisoned = heated.solver('coupling').read(field)[field].copy()
    poisoned[1] = np.nan
    attach.write_state(heated, **attach.qualified(heated, 'coupling', {field: poisoned}))
    plain.step()
    heated.step()
    before, expected = _expected(plain, body)
    kept = dict(before, **{field: poisoned})
    actual = heated.solver('coupling').read('temperature_pbd', 'temperature_body')
    for name, value in (('temperature_pbd', expected.temperature), ('temperature_body', expected.body_temperature)):
        assert_allclose(actual[name][[0, 2]], value[[0, 2]], rtol=1e-6, atol=1e-6, err_msg=name)
        assert_array_equal(actual[name][1], kept[name][1], err_msg=name)
    assert not np.array_equal(expected.temperature[1], before['temperature_pbd'][1])
