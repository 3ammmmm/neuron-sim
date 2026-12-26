"""pbd_rigid_restore as a tool of the pbd-rigid link: the committed ledger rebound to the current frame and
written back as the link's committed history and claims."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step as coupled
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.coupling.pbd_rigid.pbd_rigid_restore import restore
from neuron_sim.pbd.core import pbd_step_state
from neuron_sim.pbd.core.pbd_step_state import StepState
from neuron_sim.runtime import step_extension
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import _start

SHARED = ('link_id', 'node_id', 'rigid_id')


def pbd_link(monkeypatch, count=3, number=2):
    """The step test's pbd-rigid scene attached as ns.coupling.Link('pbd', 'rigid') and stepped once."""
    def attach(sim, plan, **arrays):
        sim.attach(ns.coupling.Options(ns.coupling.Link('pbd', 'rigid', plan=plan, **arrays)))

    monkeypatch.setattr(coupled, 'enable', attach)
    sim, _, _ = _start('reference', count, False, number)
    sim.forward()
    sim.step()
    return sim


def committed(sim):
    """The committed history of the link through the pair's own reader."""
    state = coupled.read_state(sim)
    return History(**{name: state['old_' + name][0] if name in SHARED else state['old_' + name]
                      for name in History._fields})


def written(sim, expected):
    """Assert that the link carries ``expected`` (a Restored) as its committed history and claims."""
    state = coupled.read_state(sim)
    for name in History._fields:
        stored = state['old_' + name]
        if stored.dtype == np.uint32:
            stored = stored.view(np.uint64)[..., 0]
        assert_array_equal(stored, np.broadcast_to(getattr(expected.history, name), stored.shape), err_msg=name)
    assert_array_equal(state['claimed_slot'], expected.claimed_slot)


def test_pbd_rigid_restore_tool(monkeypatch):
    sim = pbd_link(monkeypatch)
    before = step_extension.read_state(sim)
    key = coupled._key
    config = coupled._config(sim._model)
    nodes = {name: np.array(value, order='C') for name, value in coupled.read_state(sim)['nodes'].items()}
    # The link holds the committed node state of the last step; the current frame is the input the next step
    # builds from it: it starts where the last step ended, with its scratch cleared.
    for name in pbd_step_state.SCRATCH:
        nodes[name].fill(-1 if name.endswith('_slot') else 0)
    nodes['original_position'][:] = nodes['position']
    links = History(before[key('link_id')][0], before[key('generation')], before[key('link_nodes')][0],
                    before[key('link_bodies')][0], before[key('weights')], before[key('local_anchor')],
                    before[key('compliance')], before[key('constraint_valid')],
                    np.zeros_like(before[key('local_anchor')]))
    expected = restore(StepState(config.topology, nodes), links, rigid_id=np.array(config.rigid_id, np.uint64),
                       body_valid=before[key('body_valid')], history=committed(sim))
    result = sim.tool('pbd_rigid_restore')
    assert_array_equal(result.bindings, expected.bindings)
    assert_array_equal(result.body_id, expected.body_id)
    assert_array_equal(result.claimed_slot, expected.claimed_slot)
    for name in History._fields:
        assert_array_equal(getattr(result.history, name), getattr(expected.history, name))
    for name, value in expected.distance.data.items():
        assert_array_equal(result.distance.data[name], value)
    written(sim, expected)
    ledger = {key('old_' + name) for name in History._fields} | {key('claimed_slot')}
    for name, value in step_extension.read_state(sim).items():
        if name not in ledger:
            assert_array_equal(value, before[name], err_msg=name)
    count = len(before[key('body_valid')])
    cold = sim.tool('pbd_rigid_restore', reset=np.ones(count, bool))
    assert_array_equal(cold.claimed_slot, -1)
    written(sim, cold)
    assert not coupled.read_state(sim)['old_valid'].any()


def test_pbd_rigid_restore_takes_reset_as_a_list(monkeypatch):
    """reset given as a list of bools works as the same array does."""
    sim = pbd_link(monkeypatch)
    count = len(coupled.read_state(sim)['claimed_slot'])
    flags = [index % 2 == 0 for index in range(count)]
    expected = sim.tool('pbd_rigid_restore', reset=np.array(flags))
    pbd_link_sim = pbd_link(monkeypatch)
    actual = pbd_link_sim.tool('pbd_rigid_restore', reset=flags)
    assert_array_equal(actual.claimed_slot, expected.claimed_slot)
    for name in History._fields:
        assert_array_equal(getattr(actual.history, name), getattr(expected.history, name), err_msg=name)


@pytest.mark.parametrize('field,value', [('previous', b'PK\x03\x04'), ('previous', {'position': np.zeros(3)}),
                                         ('history', {'link_id': np.zeros(1)}), ('history', b'')])
def test_pbd_rigid_restore_refuses_a_checkpoint_of_another_kind(monkeypatch, field, value):
    """A pbd_restart checkpoint or another tool's dict as previous or history: ValueError, the ledger unchanged."""
    sim = pbd_link(monkeypatch)
    before = step_extension.read_state(sim)
    with pytest.raises(ValueError, match=f'pbd_rigid_restore: {field} must be'):
        sim.tool('pbd_rigid_restore', **{field: value})
    for name, array in step_extension.read_state(sim).items():
        assert_array_equal(array, before[name], err_msg=name)


def test_committed_takes_the_ids_of_a_row_with_history():
    """After set_links and Sim.reset of row 0, row 0 holds the new links with no history while rows 1-2 keep the
    history of the last step: the committed ledger takes the IDs of row 1, not the reset row's."""
    from neuron_sim.coupling.wiring import pbd_rigid_restore
    from tests.coupling.pbd_rigid.test_pbd_rigid_diverged import _reversed
    from tests.coupling.pbd_rigid.test_pbd_rigid_link_table import _attached
    from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import _links

    sim, body = _attached('reference')
    sim.step()
    sim.solver('coupling').write(**_reversed(_links(body, 0, 2)))
    sim.reset([0])
    state = step_extension.read_state(sim, 'coupling')
    valid = np.asarray(state[coupled._key('old_valid')], bool)
    assert not valid[0].any() and valid[1].any()
    history = pbd_rigid_restore.committed(sim.solver('coupling'))
    for name in SHARED:
        assert_array_equal(coupled._as_ids(getattr(history, name)),
                           coupled._as_ids(state[coupled._key('old_' + name)])[1], err_msg=name)
    assert_array_equal(np.asarray(history.valid, bool), valid)
