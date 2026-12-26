"""Every environment of the pbd-rigid link holds one link table. set_links makes the new links the reset value, so
a row Sim.reset recovers after set_links takes the current links with no history and the other rows step as they
would without the reset; a batch whose rows hold different tables is refused. On trainium set_links writes the new
link inputs into the program's reset table too, with an empty link history (``pr_old``)."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from neuron_sim.runtime import attach
from neuron_sim.runtime.step_extension import read_state
from tests.coupling.pbd_rigid.test_pbd_rigid_diverged import DEVICES, NENV, _reversed
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import _links, _start
from tests.coupling.wiring.test_cable_rigid_heat import build

key = pbd_rigid_step._key
OTHERS = [1, 2]


def _attached(device):
    sim, _, body = build(pbd_rigid_step, ('pbd', 'rigid'), partial(_start, device, NENV, False, 2))
    return sim, body


@pytest.mark.parametrize('device', DEVICES)
def test_reset_after_set_links_takes_the_current_links(device):
    sim, body = _attached(device)
    plain, _ = _attached(device)
    links = _reversed(_links(body, 0, 2))
    for each in (sim, plain):
        each.step()
        each.solver('coupling').write(**links)
    sim.reset([0])
    state = read_state(sim, 'coupling')
    for name in ('link_id', 'link_nodes', 'link_bodies'):
        equal(state[key(name)], np.broadcast_to(links[name], state[key(name)].shape), err_msg=name)
    for name in ('generation', 'weights', 'local_anchor', 'compliance', 'constraint_valid'):
        equal(state[key(name)][0], links[name][0], err_msg=name)
    equal(state[key('old_valid')][0], False)
    for each in (sim, plain):
        each.step()
    state, expected = read_state(sim, 'coupling'), read_state(plain, 'coupling')
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[OTHERS], expected[name][OTHERS], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[OTHERS], expected[name][OTHERS], err_msg=name)
    for name in ('qpos', 'qvel'):
        assert_allclose(sim.read(name)[name][OTHERS], plain.read(name)[name][OTHERS], rtol=1e-6, atol=1e-7)


def test_rows_with_different_tables_are_refused():
    sim, body = _attached('reference')
    state = read_state(sim, 'coupling')
    ids = state[key('link_id')]
    ids[0] = ids[0][::-1]
    attach.write_state(sim, **attach.qualified(sim, 'coupling', {key('link_id'): ids}))
    with pytest.raises(ValueError, match='different link tables'):
        sim.step()


# the link inputs of the trainium program set_links writes, and so makes the reset value
RESIDENT_LINKS = ('pr_routes', 'pr_identity', 'pr_constraint_valid', 'pr_weights', 'pr_local_anchor',
                  'pr_compliance')


class _ResidentSim:
    """A stand-in for a trainium Sim with the pbd-rigid program declared: it records ``write`` and the reset values
    ``_set_initial`` makes. Only the fields in ``table`` have a reset value."""

    def __init__(self, count, node_id, rigid_id, links, width, table):
        from neuron_sim.runtime import plan
        from neuron_sim.types import Binding

        runner = SimpleNamespace(spec=SimpleNamespace(links=links, width=width),
                                 topology=SimpleNamespace(node_id=node_id))
        item = pbd_rigid_step._Resident(Binding('pbd_rigid_resident', (), ()), 'integrated', (), runner=runner,
                                        rigid_id=rigid_id)
        self._device = 'trn'
        self._model = SimpleNamespace(stat={plan.EXTENSION_KEY: (item,)})
        self._data = SimpleNamespace(nenv=count, spare={'reset': dict.fromkeys(table)})
        self.written, self.initial = {}, {}

    def write(self, **fields):
        self.written.update(fields)

    def _set_initial(self, name, ids, value):
        self.initial[name] = (np.asarray(ids), np.broadcast_to(value, (len(ids), *np.shape(value)[1:])))


def _resident_links(count):
    return dict(link_id=np.array([7, 9], np.uint64), link_nodes=np.array([[10, 11], [11, 12]], np.uint64),
                link_bodies=np.array([5, 5], np.uint64), generation=np.ones((count, 2), np.uint64),
                weights=np.full((count, 2, 2), .5, np.float32),
                local_anchor=np.arange(count * 6, dtype=np.float32).reshape(count, 2, 3),
                compliance=np.full((count, 2), 1e-3, np.float32), constraint_valid=np.ones((count, 2), bool))


def test_trainium_set_links_makes_the_new_links_the_reset_value():
    count = 3
    sim = _ResidentSim(count, (10, 11, 12), (5,), 2, 2, (*RESIDENT_LINKS, 'pr_old'))
    pbd_rigid_step.set_links(sim, **_resident_links(count))
    assert set(sim.written) == set(RESIDENT_LINKS)
    assert set(sim.initial) == {*RESIDENT_LINKS, 'pr_old'}
    for name in RESIDENT_LINKS:
        ids, value = sim.initial[name]
        equal(ids, np.arange(count), err_msg=name)
        equal(value, sim.written[name], err_msg=name)
    # node slots 0, 1 and 1, 2, then body slot 0
    equal(sim.written['pr_routes'][0], [[0, 1, 0], [1, 2, 0]])
    # the recovered row has no link history: no kept record is solved
    ids, old = sim.initial['pr_old']
    equal(ids, np.arange(count))
    assert not np.any(old)


def test_trainium_set_links_leaves_fields_without_a_reset_value():
    count = 2
    sim = _ResidentSim(count, (10, 11, 12), (5,), 2, 2, ('pr_routes',))
    pbd_rigid_step.set_links(sim, **_resident_links(count))
    assert set(sim.written) == set(RESIDENT_LINKS)
    assert set(sim.initial) == {'pr_routes'}


@pytest.mark.chip
def test_trainium_reset_after_set_links_takes_the_current_links():
    sim, body = _attached('trainium')
    plain, _ = _attached('trainium')
    links = _reversed(_links(body, 0, 2))
    for each in (sim, plain):
        each.step()
        each.solver('coupling').write(**links)
    sim.reset([0])
    state = read_state(sim, 'coupling')
    for name in RESIDENT_LINKS:
        equal(state[name][0], state[name][1], err_msg=name)
    assert not np.any(state['pr_old'][0])
    for each in (sim, plain):
        each.step()
    state, expected = read_state(sim, 'coupling'), read_state(plain, 'coupling')
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[OTHERS], expected[name][OTHERS], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[OTHERS], expected[name][OTHERS], err_msg=name)
    for name in ('qpos', 'qvel'):
        assert_allclose(sim.read(name)[name][OTHERS], plain.read(name)[name][OTHERS], rtol=1e-6, atol=1e-7)
