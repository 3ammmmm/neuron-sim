"""The pbd-rigid link holds a diverged environment: a row whose PBD node, body velocity, kept link multiplier or PBD
distance history is not finite does not stop the batch. The row steps as a disabled one (its bodies take the free
Euler step), keeps its nodes and histories, shows its other outputs as a disabled row does (no load, no claimed
slot), ``diverged()`` names a row whose link state diverged, the other rows step as they would without it, and
Sim.reset recovers the row."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from neuron_sim.runtime import attach
from neuron_sim.runtime.step_extension import read_state
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import _start
from tests.coupling.wiring.test_cable_rigid_heat import build

NENV = 3
GOOD, BAD = [0, 2], 1
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]
POISONS = ['node', 'body', 'link_history', 'pbd_history']
key = pbd_rigid_step._key
# the node and history state a held row keeps
KEPT = ('pbd_position', 'pbd_velocity', 'pbd_history_valid', 'pbd_history_multiplier', key('old_valid'),
        key('old_multiplier'))
# the load outputs a held row shows as zero
ZERO = (key('qfrc_coupling'), key('body_impulse'), key('angular_impulse'))
# the outputs the step writes but never reads; a held row shows them as a disabled row does
WRITTEN = tuple(key(name) for name in pbd_rigid_step._OUTPUT if key(name) not in pbd_rigid_step.BINDING.reads)


def _attached(device, enabled=None):
    """A pbd-rigid link attached through ns.coupling.Options, and its solver handle."""
    sim, _, _ = build(pbd_rigid_step, ('pbd', 'rigid'), partial(_start, device, NENV, False, 2, enabled))
    return sim, sim.solver('coupling')


def _write(sim, **fields):
    attach.write_state(sim, **attach.qualified(sim, 'coupling', fields))


def _poison(sim, how, rows):
    state = read_state(sim, 'coupling')
    if how == 'node':
        position = state['pbd_position']
        node = np.flatnonzero(state['pbd_valid'][BAD])[0]
        position[rows, node, 0] = np.nan
        _write(sim, pbd_position=position)
    elif how == 'body':
        speed = sim.read('qvel')['qvel']
        speed[rows, 0] = np.nan
        sim.write(qvel=speed)
    elif how == 'link_history':
        valid, multiplier = state[key('old_valid')], state[key('old_multiplier')]
        valid[rows, 0] = True
        multiplier[rows, 0, 1] = np.nan
        _write(sim, **{key('old_valid'): valid, key('old_multiplier'): multiplier})
    else:
        valid, multiplier = state['pbd_history_valid'], state['pbd_history_multiplier']
        valid[rows, 0] = True
        multiplier[rows, 0] = np.nan
        _write(sim, pbd_history_valid=valid, pbd_history_multiplier=multiplier)


@pytest.mark.parametrize('how', POISONS)
@pytest.mark.parametrize('device', DEVICES)
def test_diverged_row_is_held(device, how):
    sim, handle = _attached(device)
    clean, _ = _attached(device)
    disabled, _ = _attached(device, np.array([True, False, True]))
    _poison(sim, how, BAD)
    named = [False, how != 'body', False]
    equal(handle.diverged(), named)
    held = read_state(sim, 'coupling')
    for each in (sim, clean, disabled):
        each.step()
    state, expected = read_state(sim, 'coupling'), read_state(clean, 'coupling')
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[GOOD], expected[name][GOOD], err_msg=name)
    for name in ('qpos', 'qvel'):
        assert_allclose(sim.read(name)[name][GOOD], clean.read(name)[name][GOOD], rtol=1e-6, atol=1e-7)
        if how != 'body':
            # a held row steps as a disabled one: its bodies take the free Euler step
            assert_allclose(sim.read(name)[name][BAD], disabled.read(name)[name][BAD], rtol=1e-6, atol=1e-7)
    for name in KEPT:
        equal(state[name][BAD], held[name][BAD], err_msg=name)
    for name in ZERO:
        equal(state[name][BAD], 0, err_msg=name)
    # the outputs the step only writes read as a disabled row's: claimed_slot -1 (no slot), not slot 0
    off = read_state(disabled, 'coupling')
    for name in WRITTEN:
        equal(state[name][BAD], off[name][BAD], err_msg=name)
    equal(state[key('claimed_slot')][BAD], -1)
    equal(handle.diverged(), named)
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert np.isfinite(read_state(sim, 'coupling')['pbd_position']).all()
    assert not handle.diverged().any()


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    _poison(sim, 'link_history', slice(None))
    held = read_state(sim, 'coupling')
    sim.step()
    state = read_state(sim, 'coupling')
    for name in KEPT:
        equal(state[name], held[name], err_msg=name)
    for name in ZERO:
        equal(state[name], 0, err_msg=name)
    assert handle.diverged().all()


def test_padding_does_not_count():
    """A NaN on an invalid node, an invalid PBD history slot or an invalid kept link is not divergence; the read
    names (PBD node state without the prefix) work too."""
    nodes = dict(position=np.zeros((2, 3, 3), np.float32), velocity=np.zeros((2, 3, 3), np.float32),
                 inv_mass=np.ones((2, 3), np.float32), valid=np.array([[True, True, False], [True] * 3]),
                 history_valid=np.zeros((2, 2), bool), history_multiplier=np.zeros((2, 2), np.float32))
    links = {key('old_valid'): np.zeros((2, 2), bool), key('old_multiplier'): np.zeros((2, 2, 3), np.float32),
             key('old_weights'): np.zeros((2, 2, 2), np.float32),
             key('old_local_anchor'): np.zeros((2, 2, 3), np.float32),
             key('old_compliance'): np.zeros((2, 2), np.float32)}
    state = dict(nodes, **links)
    state['position'][0, 2] = np.nan
    state['history_multiplier'][0, 1] = np.nan
    state[key('old_multiplier')][0, 1] = np.inf
    equal(pbd_rigid_step.diverged(state), [False, False])
    state[key('old_valid')][1, 1] = True
    state[key('old_compliance')][1, 1] = np.nan
    equal(pbd_rigid_step.diverged(state), [False, True])
    prefixed = dict({'pbd_' + name: value for name, value in nodes.items()}, **links)
    equal(pbd_rigid_step.diverged(prefixed), [False, True])


def _reversed(links):
    """The same links in the opposite slot order."""
    return {name: value[::-1].copy() if name in ('link_id', 'link_nodes', 'link_bodies') else value[:, ::-1].copy()
            for name, value in links.items()}


@pytest.mark.parametrize('device', DEVICES)
def test_held_row_history_follows_link_ids(device):
    """set_links reorders the links while row 1 is held: the row's kept link history moves with its link IDs, so
    each kept slot stays under the link it belongs to."""
    from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import _links

    sim, _, body = build(pbd_rigid_step, ('pbd', 'rigid'), partial(_start, device, NENV, False, 2))
    sim.step()
    _poison(sim, 'body', BAD)
    before = read_state(sim, 'coupling')
    assert before[key('old_valid')][BAD].any()
    links = _reversed(_links(body, 0, 2))
    sim.solver('coupling').write(**links)
    sim.step()
    state = read_state(sim, 'coupling')
    equal(state[key('old_link_id')][BAD], links['link_id'])
    for name in ('generation', 'weights', 'local_anchor', 'compliance', 'valid', 'multiplier'):
        equal(state[key('old_' + name)][BAD], before[key('old_' + name)][BAD][::-1], err_msg=name)
