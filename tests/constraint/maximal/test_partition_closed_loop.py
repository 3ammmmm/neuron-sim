"""Reconstruct loop state from field addresses, independently checking global rows."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal.partition_closed_loop import plan_closed_loop
from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.constraint.maximal.supported_loop_step import static as loop
from neuron_sim.constraint.maximal.supported_loop_step import reference as numpy_ref

IDS = np.array([11, 23, 47, 89])
ENDS = np.array([[0, 1], [0, 2], [1, 2], [2, 1]])
NAMES = {spec.name for spec in loop.ADVANCE.state}
BODY = {'loop_xpos', 'loop_xquat', 'loop_velocity', 'loop_omega', 'loop_inv_mass',
        'loop_inv_inertia', 'loop_fixed', 'loop_kinematic'}
MASKS = {'loop_enabled', 'loop_resident', 'loop_active', 'loop_cycle', 'loop_closure'}
HISTORY = NAMES - BODY - MASKS - {'loop_local_anchor'}


def _graph(order=(0, 1, 2, 3)):
    return loop.LoopModel(3, ENDS[list(order)], IDS[list(order)], 2, 1)


def _shard(core, ids):
    return Shard(core, len(ids), tuple((env, row) for row, env in enumerate(ids)))


def _batch(graph, ids, dtype=np.float32, *, padding=0):
    data = loop.make_data(graph, len(ids) + padding, dtype)
    data.loop_kinematic[:, 0] = True
    data.loop_inv_mass[:, 1:] = [1, 2]
    data.loop_inv_inertia[:, 1:] = np.eye(3)
    data.loop_resident[:] = graph.joint_id < 47
    for row, env in enumerate(ids):
        rng = np.random.default_rng(env)
        for name in ('loop_xpos', 'loop_velocity', 'loop_omega'):
            getattr(data, name)[row] = rng.normal(size=(3, 3))
        for edge, identity in enumerate(graph.joint_id):
            data.loop_local_anchor[row, edge] = (identity + env) * .001
            data.loop_enabled[row, edge] = identity < 47 or (env & (1 if identity == 47 else 2))
    return numpy_ref.run(graph, data)


def _apply(moves, sources, targets, shards):
    expected = {(shard.core, row): env for shard in shards for env, row in shard.rows}
    written = set()
    for move in moves:
        src, dst = move.source, move.target
        assert expected[dst.slot.core, dst.slot.local] == move.env_id
        assert dst not in written
        written.add(dst)
        assert (move.history_valid is not None) == (dst.field in HISTORY)
        if src is None:
            assert move.history_valid is False
            value = move.fill
        else:
            assert move.fill is None and src.field == dst.field
            assert move.history_valid is not False
            value = getattr(sources[src.slot.core], src.field)[src.index]
        getattr(targets[dst.slot.core], dst.field)[dst.index] = value
    return targets


def _compare(graph, batches, shards, original, ids):
    order = [IDS.tolist().index(identity) for identity in graph.joint_id]
    for shard in shards:
        for env, row in shard.rows:
            for name in NAMES:
                want = getattr(original, name)[ids.index(env)]
                if name not in BODY:
                    want = np.take(want, order, axis=1 if name.endswith('_history') else 0)
                got = getattr(batches[shard.core], name)[row]
                np.testing.assert_array_equal(got, want, strict=True, err_msg=f'{env}: {name}')


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reorder_roundtrip(count, dtype):
    graph, permuted = _graph(), _graph((3, 1, 0, 2))
    ids = list(range(101, 101 + count))
    original = _batch(graph, ids, dtype, padding=3)
    before = [_shard(5, ids)]
    after = [_shard(5, ids[::-2]), _shard(7, []), _shard(3, ids[-2::-2])]
    sources = {5: original}
    outputs = {part.core: loop.make_data(permuted, part.nenv + 1, dtype) for part in after}
    moves = plan_closed_loop(graph, before, after, sources, target_model=permuted)
    assert {move.target.field for move in moves} == set(loop.BINDING.reads + loop.BINDING.writes) == NAMES
    assert len(moves) == count * (len(BODY) + 4 * len(NAMES - BODY))
    _apply(moves, sources, outputs, after)
    _compare(permuted, outputs, after, original, ids)
    back = plan_closed_loop(permuted, after, before, outputs, target_model=graph)
    restored = _apply(back, outputs, {5: loop.make_data(graph, count, dtype)}, before)
    _compare(graph, restored, before, original, ids)


def _check_edge(result, row, edge, source, old_row, old_edge, valid):
    for name in HISTORY:
        axis = 1 if name.endswith('_history') else 0
        got = np.take(getattr(result, name)[row], edge, axis=axis)
        if valid:
            expected = np.take(getattr(source, name)[old_row], old_edge, axis=axis)
        elif name in ('loop_history_id', 'loop_history_body_id'):
            expected = -1
        else:
            expected = int(name == 'loop_no_response')
        np.testing.assert_array_equal(got, expected, err_msg=name)


def test_open_reclose_and_reuse_rows():
    graph, swapped = _graph(), _graph((1, 0, 3, 2))
    original = _batch(graph, [1, 2, 3, 4])
    before = [_shard(0, [1, 2, 3, 4])]
    after = [_shard(0, [4, 3, 2, 1])]
    opened = _batch(swapped, [1, 2, 1, 4])
    moves = plan_closed_loop(graph, before, after, {0: original}, target_model=swapped, topology={0: opened})
    _apply(moves, {0: original}, {0: opened}, after)
    for row in range(4):
        for edge, old_edge in enumerate([1, 0, 3, 2]):
            valid = edge < 2 or (row == 1 and edge == 2)
            _check_edge(opened, row, edge, original, 3 - row, old_edge, valid)
    reclosed = _batch(graph, [1, 2, 3, 4])
    moves = plan_closed_loop(swapped, after, before, {0: opened}, target_model=graph, topology={0: reclosed})
    _apply(moves, {0: opened}, {0: reclosed}, before)
    for row in range(4):
        for edge in range(4):
            valid = edge < 2 or (row == 2 and edge == 3)
            _check_edge(reclosed, row, edge, original, row, edge, valid)
    np.testing.assert_array_equal(reclosed.loop_active, original.loop_active)
    np.testing.assert_array_equal(reclosed.loop_xpos, original.loop_xpos)


@pytest.mark.parametrize('field', ['loop_history_id', 'loop_history_body_id'])
@pytest.mark.parametrize('pair', [(0, 1), (2, 3)])
def test_swapped_history_rejected_per_edge(field, pair):
    graph = _graph()
    data = _batch(graph, [3])
    values = getattr(data, field)
    values[0, list(pair)] = values[0, list(reversed(pair))]
    shards = [_shard(2, [3])]
    moves = plan_closed_loop(graph, shards, shards, {2: data})
    result = _batch(graph, [7])
    _apply(moves, {2: data}, {2: result}, shards)
    for edge in range(4):
        _check_edge(result, 0, edge, data, 0, edge, edge not in pair)


def test_dynamic_edge_stays_active_but_changes_closure_role():
    graph = _graph()
    source = _batch(graph, [3])
    target = _batch(graph, [3])
    target.loop_enabled[0, 1] = False
    target = numpy_ref.run(graph, target)
    np.testing.assert_array_equal(target.loop_active, [[True, False, True, True]])
    np.testing.assert_array_equal(target.loop_closure, [[False, False, False, True]])
    shards = [_shard(0, [3])]
    moves = plan_closed_loop(graph, shards, shards, {0: source}, topology={0: target})
    _apply(moves, {0: source}, {0: target}, shards)
    for edge in range(4):
        _check_edge(target, 0, edge, source, 0, edge, edge in (0, 3))
    np.testing.assert_array_equal(target.loop_resident, [[True, True, False, False]])


def test_empty_shards_and_removed_rows():
    assert plan_closed_loop(_graph(), [_shard(0, [])], [], {}) == ()
    assert plan_closed_loop(_graph(), [_shard(0, [9])], [_shard(1, [])], {0: _batch(_graph(), [9])}) == ()


@pytest.mark.parametrize('ids', [[8], [1, 1]])
def test_no_implicit_slot_reuse(ids):
    with pytest.raises(ValueError, match='env_id'):
        plan_closed_loop(_graph(), [_shard(0, [1])], [_shard(0, ids)], {0: _batch(_graph(), [1])})


@pytest.mark.parametrize('change', ['endpoints', 'ids', 'rounds'])
def test_incompatible_model(change):
    ends = ENDS[:, ::-1] if change == 'endpoints' else ENDS
    ids = IDS + 1 if change == 'ids' else IDS
    other = loop.LoopModel(3, ends, ids, 3 if change == 'rounds' else 2, 1)
    with pytest.raises(ValueError, match='incompatible'):
        plan_closed_loop(_graph(), [], [], {}, target_model=other)
