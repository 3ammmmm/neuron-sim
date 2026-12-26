"""Check history ownership against a per-environment ledger of directed joints."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal.loop_constraint_history import plan
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.constraint.maximal.supported_loop_step import reference as segment
from tests.support.cases.loop_edge_ownership import ENDPOINTS, expected_ids

IDS = (17, 43, 89, 101)
PATHS = np.array([(0, 0), (1, 0), (1, 0), (0, 0), (1, 0), (1, 1), (0, 1)], bool)
equal = np.testing.assert_array_equal


def _batch(paths, order=(0, 1, 2, 3), ids=IDS, ends=ENDPOINTS, dtype=np.float32):
    slots = np.asarray(order)
    graph = schema.LoopModel(3, np.asarray(ends)[slots], np.asarray(ids)[slots], 1, 1)
    data = schema.make_data(graph, len(paths), dtype)
    data.loop_resident[:] = slots < 2
    data.loop_enabled[:] = np.column_stack((np.ones((len(paths), 2), bool), paths))[:, slots]
    return graph, data


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shuffle', [False, True])
def test_frame_ledger(count, dtype, shuffle):
    random = np.random.default_rng(939)
    previous = None
    ledger = [{} for _ in range(count)]
    for frame in range(len(PATHS) + 1):
        paths = PATHS[(np.arange(count) + frame) % len(PATHS)]
        order = random.permutation(4) if shuffle else np.arange(4)
        graph, data = _batch(paths, order, dtype=dtype)
        result = plan(graph, data, previous=previous)
        removed = np.zeros((count, 4 if frame else 0), bool)
        for row, live in enumerate(expected_ids(paths)):
            before = ledger[row]
            after = {IDS[edge]: slot for slot, edge in enumerate(order) if edge in live}
            for joint in before.keys() - after.keys():
                removed[row, before[joint]] = True
            for slot, edge in enumerate(order):
                joint = IDS[edge]
                assert result.loop_active[row, slot] == (joint in after)
                assert result.loop_cycle[row, slot] == (edge in live and len(live) > 2)
                assert result.loop_closure[row, slot] == (edge in live and edge >= 2)
                assert result.initialize[row, slot] == (joint in after and joint not in before)
                assert result.source_slot[row, slot] == (before.get(joint, -1) if joint in after else -1)
            ledger[row] = after
        equal(result.invalidate, removed)
        committed = segment.run(graph, data)
        equal(committed.loop_history_id, np.where(result.loop_active, graph.joint_id, -1))
        previous = graph, committed


@pytest.mark.parametrize('change', ['id', 'direction', 'remove', 'replace_support'])
def test_changed_graph(change):
    graph, data = _batch([[1, 1]])
    previous = graph, segment.run(graph, data)
    ids, ends, order = list(IDS), list(ENDPOINTS), list(range(4))
    if change == 'id':
        ids[2] = 93
    elif change == 'direction':
        ends[2] = (2, 1)
    elif change == 'remove':
        order.pop(2)
    else:
        ids[0] = 19
    result = plan(*_batch([[1, 1]], order, ids, ends), previous=previous)
    lost = {0, 2, 3} if change == 'replace_support' else {2}
    equal(result.invalidate, [[slot in lost for slot in range(4)]])
    equal(result.initialize, [[slot in lost for slot in order]])
    equal(result.source_slot, [[-1 if slot in lost else slot for slot in order]])


def test_changed_cycle_owners_and_enabled_bridge():
    graph = schema.LoopModel(5, [(0, 1), (0, 2), (1, 3), (3, 2), (3, 0), (3, 4)], [1, 2, 3, 4, 5, 6], 1, 1)
    data = schema.make_data(graph, 1, np.float32)
    data.loop_resident[:, :2] = True
    data.loop_enabled[:] = True
    old = segment.run(graph, data)
    current = data.replace(loop_enabled=np.array([[1, 1, 1, 1, 0, 1]], bool))
    result = plan(graph, current, previous=(graph, old))
    equal(result.loop_active, [[1, 1, 1, 1, 0, 0]])
    equal(result.source_slot, [[0, 1, -1, 3, -1, -1]])
    equal(result.initialize, [[0, 0, 1, 0, 0, 0]])
    equal(result.invalidate, [[0, 0, 1, 0, 1, 0]])


def test_missing_history_does_not_claim_a_source():
    graph, data = _batch([[1, 0]])
    old = segment.run(graph, data)
    old.loop_history_id[:, 2] = -1
    old.loop_history_body_id[:, 2] = -1
    result = plan(graph, data, previous=(graph, old))
    equal(result.source_slot, [[0, 1, -1, -1]])
    equal(result.initialize, [[0, 0, 1, 0]])
    equal(result.invalidate, False)


def test_disabled_resident_is_not_active():
    graph, data = _batch([[1, 0]])
    old = segment.run(graph, data)
    current = data.replace(loop_enabled=np.array([[1, 0, 1, 0]], bool))
    result = plan(graph, current, previous=(graph, old))
    equal(result.source_slot, [[0, -1, -1, -1]])
    equal(result.invalidate, [[0, 1, 1, 0]])
    equal(result.initialize, False)


@pytest.mark.parametrize('error', ['duplicate', 'revoked', 'endpoint', 'activity'])
def test_reject_invalid_commit(error):
    graph, data = _batch([[0, 0]])
    old = segment.run(graph, data)
    if error == 'duplicate':
        old.loop_history_id[0, 1] = IDS[0]
    elif error == 'revoked':
        old.loop_history_id[0, 2] = IDS[2]
        old.loop_history_body_id[0, 2] = ENDPOINTS[2]
    elif error == 'endpoint':
        old.loop_history_body_id[0, 0] = (1, 0)
    else:
        old.loop_active[0, 0] = False
    with pytest.raises(ValueError, match='history identity|loop_active'):
        plan(graph, data, previous=(graph, old))


def test_reject_duplicate_joint_declaration():
    with pytest.raises(ValueError, match='unique joint'):
        _batch([[1, 1]], ids=[17, 43, 89, 89])


@pytest.mark.parametrize('resident', [(0, 0, 0, 0), (0, 1, 0, 0), (1, 1, 1, 0), (1, 1, 1, 1)])
def test_any_resident_count(resident):
    """Any resident mask the step accepts plans like the step's own active edges."""
    graph, data = _batch([[1, 0], [0, 1], [1, 1]])
    data.loop_resident[:] = np.asarray(resident, bool)
    old = segment.run(graph, data)
    result = plan(graph, data, previous=(graph, old))
    equal(result.loop_active, old.loop_active)
    equal(result.source_slot, np.where(old.loop_active, np.arange(4), -1))
    equal(result.initialize, False)
    equal(result.invalidate, False)
