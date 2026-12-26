from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.fem_rigid.fem_coupling_shard import CouplingFrame
from neuron_sim.runtime.shard.shard_state_migration import Shard, Slot
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange


def _model(dtype=np.float32, count=4):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    points = np.array([[.25, .25, .25], [.25, .25, -.25], [.125, .25, .25], [3, 3, 3]], dtype)[:count]
    model = fem_rigid_exchange.bind(
        reference, np.array([[0, 1, 2, 3], [0, 2, 1, 4]]), points, np.tile([0, 1], (count, 1)),
        np.array([1, 0, 1, 2])[:count], np.zeros_like(points), 3, node_id=np.array([51, 17, 9, 28, 61]),
        element_id=np.array([98, 32]), link_id=np.array([80, 11, 7, 42])[:count])
    return replace(model, arrays=dict(model.arrays, body_key=np.array([600, 200, 300])))


def _part(core, ids):
    return Shard(core, len(ids), tuple((env, local) for local, env in enumerate(ids)))


HOME = (_part(3, [19]),)
HERE = Slot(3, 0)


def _loads(dtype=np.float32, scale=1):
    return [(link, np.arange(1, 7, dtype=dtype) * (scale * factor)) for link, factor in [(7, -2), (11, 5), (80, 3)]]


def _frame():
    return CouplingFrame(_model(), HOME, 0, 8, {19: (0, 3, 8)})


def test_attachment_identity():
    frame = _frame()
    assert frame.node_ids == {51, 17, 9, 28, 61}
    assert frame.body_keys == {600, 200}
    assert {key: (link.element_id, link.node_id, link.body_key) for key, link in frame.attachments.items()} == {
        80: (98, (51, 17, 9, 28), 200), 11: (32, (51, 9, 17, 61), 600), 7: (98, (51, 17, 9, 28), 200)}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_roundtrip(dtype, count):
    ids = [100 + 3 * index for index in range(count)]
    home = (_part(1, ids), _part(8, []))
    away = (_part(8, ids[::-2]), _part(1, ids[-2::-2] if count > 1 else []))
    clocks = {env: ((2, 3, 5, 10) if index % 2 else (2, 6, 10)) for index, env in enumerate(ids)}
    frame = CouplingFrame(_model(dtype), home, 2, 10, clocks)
    for local, env in enumerate(ids):
        stop = clocks[env][1]
        loads = _loads(dtype, env * (stop - 2))
        frame.stage(Slot(1, local), env, 0, 2, stop, loads)
        loads[0][1][:] = 0
        if local % 2:
            frame.settle(Slot(1, local), env, 0, 2, stop)
    frame.migrate(away)
    for part in away:
        for env, local in part.rows:
            slot = Slot(part.core, local)
            row = frame.rows[slot]
            assert (row.env_id, row.edges, row.settled) == (env, clocks[env], ids.index(env) % 2)
            if not row.settled:
                frame.settle(slot, env, 0, 2, clocks[env][1])
            for index in range(1, len(clocks[env]) - 1):
                start, end = clocks[env][index:index + 2]
                frame.stage(slot, env, index, start, end, _loads(dtype, (end - start) * (env + index)))
    frame.migrate(home)
    for local, env in enumerate(ids):
        slot = Slot(1, local)
        assert frame.rows[slot].env_id == env
        for index in range(1, len(clocks[env]) - 1):
            frame.settle(slot, env, index, *clocks[env][index:index + 2])
    result = frame.publish()
    assert set(result) == {(env, body) for env in ids for body in (200, 600)}
    for local, env in enumerate(ids):
        total = 8 * env + (12 if local % 2 else 4)
        expected = np.array([1, 2, 3, 4, 5, 6]) * total
        assert result[env, 200].dtype == dtype
        assert_array_equal(result[env, 200], expected)
        assert_array_equal(result[env, 600], 5 * expected)
    frame.migrate(away)
    with pytest.raises(ValueError, match='published'):
        frame.publish()


def test_empty_connections():
    frame = CouplingFrame(_model(count=0), HOME, 0, 1, {19: (0, 1)})
    assert not frame.node_ids and not frame.body_keys
    frame.stage(HERE, 19, 0, 0, 1, [])
    with pytest.raises(ValueError, match='incomplete'):
        frame.publish()
    frame.settle(HERE, 19, 0, 0, 1)
    assert frame.publish() == {}


def test_empty_shard_only():
    frame = CouplingFrame(_model(), [_part(2, [])], 0, 1, {})
    frame.migrate([_part(4, [])])
    assert not frame.rows and frame.publish() == {}


def test_non_integer_identity():
    frame = _frame()
    with pytest.raises(ValueError, match='substep'):
        frame.stage(HERE, 19, False, 0, 3, _loads())
    with pytest.raises(ValueError, match='link'):
        frame.stage(HERE, 19, 0, 0, 3, [*_loads()[:2], (80.0, np.zeros(6, np.float32))])


@pytest.mark.parametrize('times', [(0, 8, 8), (1, 8), (0, 7), (0, 5, 2, 8), (0, np.nan, 8), ()])
def test_bad_clock(times):
    with pytest.raises(ValueError, match='window'):
        CouplingFrame(_model(), HOME, 0, 8, {19: times})


@pytest.mark.parametrize('field', ['body_key', 'link_id', 'node_id', 'element_id'])
def test_duplicate_identity(field):
    model = _model()
    values = getattr(model, field).copy()
    values[0] = values[1]
    with pytest.raises(ValueError, match='identities'):
        CouplingFrame(replace(model, arrays={**model.arrays, field: values}), HOME, 0, 1, {19: (0, 1)})


@pytest.mark.parametrize('target', [(_part(1, [19]), _part(4, [19])), (), (_part(1, [18]),),
                                    (Shard(2, 2, [(19, 1), (21, 1)]),)])
def test_invalid_migration_is_atomic(target):
    frame = _frame()
    frame.stage(HERE, 19, 0, 0, 3, _loads())
    with pytest.raises(ValueError):
        frame.migrate(target)
    frame.settle(HERE, 19, 0, 0, 3)
    assert frame.rows[HERE].settled == 1


@pytest.mark.parametrize('extra', [[], [_loads()[0]], [(42, np.zeros(6, np.float32))], [(80, np.full(6, np.inf))]])
def test_invalid_sources(extra):
    frame = _frame()
    with pytest.raises(ValueError):
        frame.stage(HERE, 19, 0, 0, 3, _loads()[:2] + extra)
    assert not frame.rows[HERE].staged


def test_missing_duplicate_or_wrong_interval():
    frame = _frame()
    for args in [(1, 3, 8), (0, 0, 8), (0, 1, 3)]:
        with pytest.raises(ValueError, match='substep'):
            frame.stage(HERE, 19, *args, _loads())
    frame.stage(HERE, 19, 0, 0, 3, _loads())
    with pytest.raises(ValueError, match='substep'):
        frame.stage(HERE, 19, 0, 0, 3, _loads())
    frame.settle(HERE, 19, 0, 0, 3)
    for args in [(0, 0, 3), (1, 3, 8)]:
        with pytest.raises(ValueError, match='substep'):
            frame.settle(HERE, 19, *args)
    with pytest.raises(ValueError, match='incomplete'):
        frame.publish()


def test_no_partial_publish_or_stale_owner():
    frame = CouplingFrame(_model(), [_part(3, [19, 31])], 0, 1, {19: (0, 1), 31: (0, 1)})
    for local, env in enumerate([19, 31]):
        frame.stage(Slot(3, local), env, 0, 0, 1, _loads(scale=env))
    frame.settle(HERE, 19, 0, 0, 1)
    frame.migrate([_part(3, [31, 19])])
    with pytest.raises(ValueError, match='owner'):
        frame.settle(Slot(3, 1), 31, 0, 0, 1)
    with pytest.raises(ValueError, match='incomplete'):
        frame.publish()
    frame.settle(HERE, 31, 0, 0, 1)
    assert_array_equal(frame.publish()[19, 200], [19, 38, 57, 76, 95, 114])
