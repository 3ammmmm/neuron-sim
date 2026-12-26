"""The fem-rigid link holds a diverged environment: a row whose FEM holds a NaN on a node does not stop the batch.
The row keeps its FEM state, puts no load on its bodies, shows no link exchange, its frame counter stays in step,
``diverged()`` names it, the other rows step as they would without it, and Sim.reset recovers the row."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.runtime.step_extension import read_state
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import _scene
from tests.coupling.wiring.test_cable_rigid_heat import build

NENV = 3
GOOD, BAD = [0, 2], 1
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]


def _attached(device, history=False):
    """A fem-rigid link attached through ns.coupling.Options, and its solver handle."""
    sim, _, _, _ = build(fem_rigid_step, ('fem', 'rigid'), partial(_scene, NENV, device, history, (0, 1)))
    return sim, sim.solver('coupling')


def _poison(handle, rows, field='position'):
    value = handle.read(field)[field]
    value[rows, 1, 0] = np.nan
    handle.write(**{field: value})


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('history', [False, True])
@pytest.mark.parametrize('field', ['position', 'velocity'])
def test_diverged_row_is_held(device, history, field):
    sim, handle = _attached(device, history)
    clean, _ = _attached(device, history)
    _poison(handle, BAD, field)
    equal(handle.diverged(), [False, True, False])
    held = read_state(sim, 'coupling')
    sim.step()
    clean.step()
    actual, expected = read_state(sim, 'coupling'), read_state(clean, 'coupling')
    for name, value in actual.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[GOOD], expected[name][GOOD], err_msg=name)
    for name in state.STATE:
        equal(actual[name][BAD], held[name][BAD], err_msg=name)
    for name in ('qfrc_coupling', 'body_impulse', 'angular_impulse', 'support_impulse', 'support_angular_impulse'):
        equal(actual[name][BAD], 0, err_msg=name)
    equal(actual['link_active_id'][BAD], -1)
    equal(actual['substep_position'][BAD], np.broadcast_to(held['position'][BAD], actual['substep_position'][BAD].shape))
    equal(actual['fem_frame'], held['fem_frame'] + 1)
    # the clean link loads the body, so a load of zero on the held row is a real difference
    assert np.abs(expected['qfrc_coupling']).max() > 0
    assert_allclose(sim.read('qvel')['qvel'][GOOD], clean.read('qvel')['qvel'][GOOD], rtol=1e-6, atol=1e-7)
    equal(handle.diverged(), [False, True, False])
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert np.isfinite(handle.read('position')['position']).all()


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    _poison(handle, slice(None))
    held = read_state(sim, 'coupling')
    sim.step()
    actual = read_state(sim, 'coupling')
    for name in state.STATE:
        equal(actual[name], held[name], err_msg=name)
    equal(actual['qfrc_coupling'], 0)
    equal(actual['fem_frame'], held['fem_frame'] + 1)
    assert handle.diverged().all()
    # the frames stay in step, so the rows step again once reset
    sim.reset()
    sim.step()
    assert not handle.diverged().any()
