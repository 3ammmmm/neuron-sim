"""Exact ownership checks against per-environment full identity tables, then the kernel against the reference.

The kernel cases replay identical ledger transactions in NKI and scheduled trn2 BIR.
"""

import inspect
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import static as cloth_rigid_exchange
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as fem_rigid_exchange
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as mpm_rigid_exchange
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as sph_rigid_exchange
from neuron_sim.coupling.exchange.coupling_history_reset import static as ports
from neuron_sim.coupling.deformable.mpm_pbd_attachment.static import History as Particle
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History as Pbd
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.coupling.exchange.coupling_history_reset import reference as coupling_history_reset
from neuron_sim.coupling.exchange.coupling_history_reset.reference import run
from neuron_sim.coupling.exchange.coupling_history_reset import reference
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch

Cable = ports.CableHistory
families = pytest.mark.parametrize('family', [Cable, Pbd, Particle])


def _snapshot(family, count, order, dtype=np.float32, new=False):
    links = np.array(order, np.int64)
    rows = np.arange(count)[:, None]
    ids = np.broadcast_to(links, (count, len(links))).copy()
    code = 100 * rows + ids
    vectors = np.stack((code, -code - 1, (ids % 3 - 1) * code), -1).astype(dtype)
    if new:
        vectors.fill(999)
    if family is Cable:
        return Cable(np.arange(count) + (400 if new else 7), ids, vectors, ids % 2 + 50,
                     ids % 2 + 60, np.where(ids % 2, 12, -1), (ids / 4).astype(dtype))
    nodes = np.stack((links, links + 100), -1)
    weights = np.broadcast_to(np.array([.25, .75], dtype), (*ids.shape, 2)).copy()
    compliance = (code / 256).astype(dtype)
    valid = np.ones(ids.shape, bool)
    if family is Particle:
        return Particle(dtype(.25 if new else .125), ids, ids + 10, np.tile(nodes, (count, 1, 1)),
                        weights, compliance, vectors, valid)
    return Pbd(links, ids + rows, nodes, links % 2 + 60, weights,
               np.zeros_like(vectors), compliance, valid, vectors)


def _key(state, env, slot):
    index = env, slot
    if isinstance(state, Cable):
        if state.history_id[index] < 0:
            return None
        node = state.target_node[index]
        endpoint = ('node', node) if node >= 0 else ('arc', state.coordinate[index])
        return state.history_id[index], state.target_cable[index], state.rigid_id[index], endpoint
    if not state.valid[index]:
        return None
    material = tuple(state.weights[index]), state.compliance[index]
    if isinstance(state, Particle):
        return state.constraint_id[index], state.target_id[index], tuple(state.node_id[index]), material
    return (state.link_id[slot], state.generation[index], state.rigid_id[slot], tuple(state.node_id[slot]),
            tuple(state.local_anchor[index]), material)


def _verify(selected, old, current):
    cable = isinstance(current, Cable)
    source = old.history_impulse if cable else old.multiplier
    shape = current.history_id.shape if cable else current.valid.shape
    expected = np.zeros((*shape, 3), source.dtype)
    slots = np.full(shape, -1, np.intp)
    for env in range(len(selected)):
        if selected[env]:
            continue
        ledger = {_key(old, env, slot): slot for slot in range(source.shape[1])}
        ledger.pop(None, None)
        for slot in range(shape[1]):
            key = _key(current, env, slot)
            if key in ledger:
                slots[env, slot] = ledger[key]
                expected[env, slot] = source[env, ledger[key]]
    if cable:
        reference = current._replace(committed=np.where(selected, -1, old.committed),
                                     history_id=np.where(slots < 0, -1, current.history_id), history_impulse=expected)
    else:
        reference = current._replace(valid=slots >= 0, multiplier=expected)
        if isinstance(current, Particle):
            reference = reference._replace(timestep=old.timestep)
    inputs = [selected, *old, *current]
    saved = [field.copy() for field in inputs]
    result = run(selected, old, current)
    np.testing.assert_array_equal(result.claimed_slot, slots, strict=True)
    assert type(result.history) is type(current)
    for actual, target in zip(result.history, reference, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
        assert not any(np.shares_memory(actual, field) for field in inputs)
    for field, before in zip(inputs, saved, strict=True):
        np.testing.assert_array_equal(field, before, strict=True)
    return result.history


@families
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_reverse_and_partial_reset(family, dtype, count):
    old = _snapshot(family, count, [11, 12, 13, 14], dtype)
    current = _snapshot(family, count, [14, 13, 12, 11], dtype, True)
    mask = np.zeros(count, bool)
    if count > 1:
        mask[[count - 1, 0, 2]] = True
    if family is Cable:
        current.coordinate[:, 1] += 100
        old.history_id[1::3, 0] = -1
        current.history_id[2::3, 1] = -1
    else:
        old.valid[1::3, 0] = False
        current.valid[2::3, 1] = False
    once = _verify(mask, old, current)
    twice = _verify(mask, once, current)
    _verify(~mask, twice, current)


@pytest.mark.parametrize(('family', 'field'), [
    (Cable, 'target_cable'), (Cable, 'target_node'), (Cable, 'coordinate'), (Cable, 'rigid_id'),
    (Cable, 'history_id'), (Pbd, 'link_id'), (Pbd, 'generation'), (Pbd, 'rigid_id'), (Pbd, 'node_id'),
    (Pbd, 'weights'), (Pbd, 'compliance'), (Pbd, 'local_anchor'), (Particle, 'constraint_id'),
    (Particle, 'target_id'), (Particle, 'node_id'), (Particle, 'weights'), (Particle, 'compliance'),
])
def test_same_slot_replacement(family, field):
    old = _snapshot(family, 7, [12, 14, 11])
    current = _snapshot(family, 7, [12, 14, 11], new=True)
    array = getattr(current, field)
    if family is Pbd and field in ('link_id', 'rigid_id', 'node_id'):
        array[0] += 10
    elif field == 'weights':
        array[::2, 0] = [.75, .25]
    else:
        array[::2, 0] += 10
    _verify(np.zeros(7, bool), old, current)


@families
def test_delete_then_recreate(family):
    old = _snapshot(family, 7, [11, 12, 13])
    mask = np.zeros(7, bool)
    for order in ([13, 11], [12, 13, 11, 17], [], [11, 12]):
        old = _verify(mask, old, _snapshot(family, 7, order, new=True))


@pytest.mark.parametrize('family', [Cable, Particle])
def test_environment_local_order(family):
    old = _snapshot(family, 129, [11, 12, 13, 14])
    current = _snapshot(family, 129, [11, 12, 13, 14], new=True)
    for env in range(129):
        for field in current:
            if np.ndim(field) >= 2:
                field[env] = np.roll(field[env], env % 4, axis=0)
    _verify(np.isin(np.arange(129), [1, 127]), old, current)


@families
@pytest.mark.parametrize('duplicate_old', [False, True])
def test_reject_ambiguous_identity(family, duplicate_old):
    good = _snapshot(family, 7, [11, 12])
    bad = _snapshot(family, 7, [11, 11])
    with pytest.raises(ValueError, match='duplicate'):
        run(np.zeros(7, bool), bad if duplicate_old else good, good if duplicate_old else bad)


@families
def test_reject_wrong_environment_count(family):
    with pytest.raises(ValueError, match='shape'):
        run(np.zeros(7, bool), _snapshot(family, 1, [11]), _snapshot(family, 7, [11]))


@families
def test_first_use_and_all_reset(family):
    current = _snapshot(family, 7, [11, 12], new=True)
    cold = run(np.zeros(7, bool), None, current)
    cleared = _verify(np.ones(7, bool), current, current)
    np.testing.assert_array_equal(cold.claimed_slot, -1)
    for actual, expected in zip(cold.history, cleared, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('exchange', [cloth_rigid_exchange, sph_rigid_exchange, fem_rigid_exchange, mpm_rigid_exchange])
def test_no_link_history(exchange):
    assert not set(exchange.BINDING.reads).intersection({'history', 'history_id', 'history_impulse'})
    for old in ((), _snapshot(Cable, 7, [11])):
        assert run(np.arange(7) % 2 == 0, old, ()) == ((), ())


def test_binding_and_cable_exchange_handoff():
    assert coupling_history_reset.BINDING is ports.BINDING
    assert tuple(inspect.signature(run).parameters) == ports.BINDING.reads
    assert ports.Result._fields == ports.BINDING.writes
    old = _snapshot(Cable, 2, [11, 13])
    current = _snapshot(Cable, 2, [13, 11], new=True)
    history = _verify(np.array([True, False]), old, current)
    zeros = np.zeros((2, 1, 3), np.float32)
    scalar = np.ones((2, 2), np.float32)
    frame = np.array([0, 9])
    exchange = cable_rigid_exchange.run(
        np.full((2, 1), 51), np.zeros((2, 1), bool), np.full((2, 1, 1), 12), zeros[..., :1],
        zeros[:, None], zeros[:, None], current.history_id, current.target_cable, current.target_node,
        current.coordinate, np.zeros((2, 2), int), np.zeros_like(history.history_impulse), scalar, scalar, scalar,
        zeros, np.tile(np.array([1, 0, 0, 0], np.float32), (2, 1, 1)), zeros, zeros, .25, frame, frame,
        history.committed, history.history_id, history.history_impulse)
    np.testing.assert_array_equal(exchange.history_id, current.history_id)
    np.testing.assert_array_equal(exchange.history_impulse[0], 0)
    np.testing.assert_array_equal(exchange.history_impulse[1], old.history_impulse[1, ::-1])


FAMILIES = (Cable, Pbd, Particle)
FIELDS = {
    Cable: ('history_id', 'target_cable', 'rigid_id', 'target_node', 'coordinate'),
    Pbd: ('link_id', 'generation', 'node_id', 'rigid_id', 'weights', 'local_anchor', 'compliance'),
    Particle: ('constraint_id', 'target_id', 'node_id', 'weights', 'compliance'),
}
CASES = [(family, case) for family in FAMILIES for case in (
    'single', 'mixed', 'tail', 'cold', 'other', 'invalid', 'twice', 'delete', 'empty', 'wide', 'shrink', 'all',
    'unsigned', *FIELDS[family])]


@pytest.fixture(scope='module')
def programs():
    return {}


def _compare(actual, expected):
    np.testing.assert_array_equal(actual.claimed_slot, expected.claimed_slot, strict=True)
    assert type(actual.history) is type(expected.history)
    for name, result, target in zip(expected.history._fields, actual.history, expected.history, strict=True):
        np.testing.assert_array_equal(result, target, strict=True, err_msg=name)
        assert result.tobytes() == target.tobytes(), name


def _transaction(mode, programs, folder, selected, previous, current):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.exchange.coupling_history_reset import kernel

    assert kernel.BINDING is ports.BINDING
    expected = reference.run(selected, previous, current)
    with patch.object(reference, 'run', side_effect=AssertionError('device path called the NumPy reference')):
        if mode == 'nki':
            with _testing.simulator_only():
                actual = kernel.run(selected, previous, current)
        else:
            spec, data = kernel.bind(selected, previous, current)

            def launch(leaf, *args):
                return _launch(programs, spec, leaf, args, folder)

            actual = kernel.execute(kernel.build(spec), data, launch)
    _compare(actual, expected)
    return actual.history


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('family', 'case'), CASES)
def test_history(mode, family, case, programs, tmp_path):
    count = {'single': 1, 'tail': 129}.get(case, 7)
    selected = np.arange(count) % 3 == 1
    old = _snapshot(family, count, [11, 12, 13])
    current = _snapshot(family, count, [12, 13, 11], new=True)
    if case == 'cold':
        old = None
    elif case == 'other':
        old = _snapshot(FAMILIES[FAMILIES.index(family) - 1], count, [11, 12, 13])
    elif case == 'invalid':
        if family is Cable:
            old.history_id[::2, 0] = -1
            current.history_id[::3, 1] = -1
            old.history_impulse[::2, 0] = np.nan
        else:
            old.valid[::2, 0] = False
            current.valid[::3, 1] = False
            old.multiplier[::2, 0] = np.nan
            old.weights[::2, 0] = np.nan
    elif case == 'wide':
        for state in (old, current):
            field = getattr(state, FIELDS[family][0])
            field += 2**52 + 2**30
            if family is Cable:
                state.committed[:] += 2**48 + 2**28
        getattr(current, FIELDS[family][0])[..., 0] += 4
        getattr(current, FIELDS[family][0])[..., 1] += 2**32
    elif case == 'unsigned':
        name = 'rigid_id' if family is Cable else 'node_id'
        old, current = (state._replace(**{name: getattr(state, name).astype(np.uint64) + 2**63})
                        for state in (old, current))
        getattr(current, name).flat[0] -= 2**63
    elif case == 'all':
        selected.fill(True)
    elif case == 'shrink':
        current = _snapshot(family, count, [13, 11], new=True)
    elif case in FIELDS[family]:
        field = getattr(current, case)
        if family is Pbd and case in ('link_id', 'rigid_id', 'node_id'):
            field[0] += 10
        elif field.dtype.kind == 'f':
            field[::2, 0] = np.nextafter(field[::2, 0], np.float32(1.5))
        else:
            field[::2, 0] += 10
    elif case == 'mixed' and family is Cable:
        current.coordinate[:, 1] = np.nan
    elif case == 'tail' and family is not Pbd:
        for field in current:
            if np.ndim(field) >= 2:
                field[::2] = field[::2, ::-1]
    elif case == 'delete':
        current = _snapshot(family, count, [13, 17, 11], new=True)
    elif case == 'empty':
        current = _snapshot(family, count, [], new=True)
    history = _transaction(mode, programs, tmp_path, selected, old, current)
    if case in ('twice', 'delete', 'empty', 'shrink'):
        later = _snapshot(family, count, [11, 12, 13], new=True)
        _transaction(mode, programs, tmp_path / 'again', np.arange(count) % 3 == 0, history, later)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['slot', 'valid', 'environment'])
def test_nki_detect_corruption(fault):
    from neuron_sim.coupling.exchange.coupling_history_reset import kernel

    selected = np.arange(7) == 1
    old = _snapshot(Particle, 7, [11, 12, 13])
    current = _snapshot(Particle, 7, [12, 13, 11], new=True)
    expected = reference.run(selected, old, current)
    spec, data = kernel.bind(selected, old, current)

    def corrupt(leaf, *args):
        slots, values, valid = leaf.simulate_batch(*args)
        if fault == 'slot':
            slots[0, 0, 0] = 0
        elif fault == 'valid':
            valid[1, 0, 0] = 1
        else:
            values[0] = values[2]
        return slots, values, valid

    actual = kernel.execute(kernel.build(spec), data, corrupt)
    with pytest.raises(AssertionError):
        _compare(actual, expected)


@pytest.mark.simulator
def test_nki_no_ledger():
    from neuron_sim.coupling.exchange.coupling_history_reset import kernel

    selected = np.arange(7) % 2 == 0
    old = _snapshot(Cable, 7, [11])
    assert kernel.run(selected, old, ports.EMPTY) == reference.run(selected, old, ports.EMPTY)
