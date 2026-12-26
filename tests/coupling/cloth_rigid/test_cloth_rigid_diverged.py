"""The cloth-rigid link holds a diverged environment: a row whose cloth holds a NaN on a live node does not stop the
batch. The row keeps its cloth, puts no load on its bodies, shows no exchange, ``diverged()`` names it, the other
rows step as they would without it, and Sim.reset recovers the row."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
from neuron_sim.runtime import attach
from neuron_sim.runtime.step_extension import read_state
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case, _start
from tests.coupling.wiring.test_cable_rigid_heat import build

NENV = 3
GOOD, BAD = [0, 2], 1
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]
# the cloth state the step keeps for a held row
KEPT = ('cloth_position', 'cloth_velocity', 'cloth_seam_active', 'cloth_seam_damage')


def _attached(device):
    """A cloth-rigid link attached through ns.coupling.Options, and its solver handle."""
    mesh, frames = _case(NENV, True)
    sim = build(cloth_rigid_step, ('cloth', 'rigid'), partial(_start, device, mesh, frames[0]))
    return sim, sim.solver('coupling')


def _poison(sim, rows, node=1):
    position = read_state(sim, 'coupling')['cloth_position']
    position[rows, node, 0] = np.nan
    attach.write_state(sim, **attach.qualified(sim, 'coupling', {'cloth_position': position}))


@pytest.mark.parametrize('device', DEVICES)
def test_diverged_row_is_held(device):
    sim, handle = _attached(device)
    clean, _ = _attached(device)
    _poison(sim, BAD)
    equal(handle.diverged(), [False, True, False])
    held = read_state(sim, 'coupling')
    sim.step()
    clean.step()
    state, expected = read_state(sim, 'coupling'), read_state(clean, 'coupling')
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[GOOD], expected[name][GOOD], err_msg=name)
    for name in KEPT:
        equal(state[name][BAD], held[name][BAD], err_msg=name)
    equal(state['qfrc_coupling'][BAD], 0)
    equal(state['exchange_active_id'][BAD], -1)
    equal(state['exchange_point_force'][BAD], 0)
    # the clean link loads the bodies, so a load of zero on the held row is a real difference
    assert np.abs(expected['qfrc_coupling']).max() > 0
    assert_allclose(sim.read('qvel')['qvel'][GOOD], clean.read('qvel')['qvel'][GOOD], rtol=1e-6, atol=1e-7)
    equal(handle.diverged(), [False, True, False])
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert np.isfinite(read_state(sim, 'coupling')['cloth_position']).all()


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    _poison(sim, slice(None))
    held = read_state(sim, 'coupling')
    sim.step()
    state = read_state(sim, 'coupling')
    for name in KEPT:
        equal(state[name], held[name], err_msg=name)
    equal(state['qfrc_coupling'], 0)
    assert handle.diverged().all()


def test_padding_node_does_not_count():
    """A NaN in a node slot at or beyond the environment's cloth_count is padding, not divergence."""
    state = dict(cloth_position=np.zeros((2, 4, 3), np.float32), cloth_velocity=np.zeros((2, 4, 3), np.float32),
                 cloth_count=np.array([3, 4], np.int32))
    state['cloth_position'][0, 3] = np.nan
    equal(cloth_rigid_step.diverged(state), [False, False])
    state['cloth_velocity'][1, 3, 2] = np.inf
    equal(cloth_rigid_step.diverged(state), [False, True])
