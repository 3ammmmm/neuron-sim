"""Supported loop archive identities and first post-restore advance."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal import closed_loop_restore as checkpoint
from neuron_sim.runtime import launcher, loader
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.constraint.maximal.supported_loop_step import reference as segment
from tests.support.cases import loop_step_reference as bars

IDS = np.array([13, 21, 34, 55], np.int32)
PATHS = np.array([[False, False], [True, False], [False, True], [True, True]])
ORDER = [3, 0, 2, 1]
TRACES = ('loop_impulse', 'loop_position_history', 'loop_velocity_history')
equal = np.testing.assert_array_equal


def _batch(paths=PATHS, order=None, dtype=np.float32, rounds=(1, 2)):
    slots = np.arange(4) if order is None else np.asarray(order)
    graph = schema.LoopModel(3, bars.EDGES[slots], IDS[slots], *rounds)
    data = schema.make_data(graph, len(paths), dtype)
    data.loop_inv_mass[:] = [0, 1, 1]
    data.loop_inv_inertia[:, 1:] = 8 * np.eye(3)
    data.loop_kinematic[:, 0] = True
    data.loop_local_anchor[:] = bars.ANCHORS[slots]
    data.loop_resident[:] = slots < 2
    data.loop_enabled[:] = np.column_stack((np.ones((len(paths), 2), bool), paths))[:, slots]
    return graph, _feed(data, bars.initial_state(dtype, len(paths)))


def _feed(data, state):
    return data.replace(**{'loop_' + name: value for name, value in state._asdict().items()})


def _state(data):
    return bars.State(*(getattr(data, 'loop_' + name) for name in bars.State._fields))


def _committed():
    graph, data = _batch()
    result = segment.run(graph, data)
    for index, name in enumerate(TRACES, 1):
        field = getattr(result, name)
        field[:] = np.arange(field.size).reshape(field.shape) + 1000 * index
        field[...] *= result.loop_active.reshape((4,) + (1,) * (field.ndim - 3) + (4, 1))
    return graph, result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disk_reorder_and_first_advance(dtype, tmp_path):
    graph, data = _batch(dtype=dtype, rounds=(40, 64))
    first = bars.loop_step(bars.initial_state(dtype, 4), 1, PATHS)
    committed = segment.run(graph, _feed(data, first.free))
    archive = tmp_path / 'supported.npz'
    np.savez(archive, **checkpoint.save(graph, committed))
    reordered, target = _batch(order=ORDER, dtype=dtype, rounds=(40, 64))
    target.loop_response.fill(7)
    with np.load(archive, allow_pickle=False) as saved:
        restored = checkpoint.restore(reordered, target, saved)
    for actual, expected in zip(_state(restored), first.state, strict=True):
        equal(actual, expected)
    valid = first.valid[:, ORDER]
    equal(restored.loop_active, valid)
    equal(restored.loop_cycle, valid & PATHS.any(axis=1)[:, None])
    equal(restored.loop_closure, valid & (np.array(ORDER) >= 2))
    equal(restored.loop_history_id, np.where(valid, IDS[ORDER], -1))
    equal(restored.loop_history_body_id, np.where(valid[..., None], bars.EDGES[ORDER], -1))
    equal(restored.loop_response, 0)
    equal(restored.loop_no_response, True)
    for name in TRACES:
        equal(getattr(restored, name), getattr(committed, name)[..., ORDER, :])
    paths = np.roll(PATHS, 1, axis=0)
    second = bars.loop_step(first.state, 2, paths)
    predicted = bars.loop_step(_state(restored), 2, paths).free
    resumed = segment.run(reordered, _feed(restored, predicted).replace(loop_enabled=second.valid[:, ORDER]))
    for actual, expected in zip(_state(resumed), second.state, strict=True):
        equal(actual, expected)
    equal(resumed.loop_history_id, np.where(second.valid[:, ORDER], IDS[ORDER], -1))
    equal(resumed.loop_velocity_history[:, -1], second.velocity_error[:, ORDER])
    equal(resumed.loop_position_history[:, -1], np.where(second.valid[..., None], second.position_error, 0)[:, ORDER])


def test_open_switch_reclose_and_disabled_support():
    graph, source = _committed()
    _, target = _batch(PATHS[[1, 2, 0, 3]])
    target.loop_enabled[3, 0] = False
    for name in TRACES:
        getattr(target, name).fill(-9)
    restored = checkpoint.restore(graph, target, checkpoint.save(graph, source))
    equal(restored.loop_active, target.loop_enabled)
    equal(restored.loop_cycle, [[1, 1, 1, 0], [1, 1, 0, 1], [0] * 4, [0, 0, 1, 1]])
    equal(restored.loop_closure, [[0, 0, 1, 0], [0, 0, 0, 1], [0] * 4, [0, 0, 0, 1]])
    ids = np.array([[13, 21, -1, -1]] * 3 + [[-1, 21, -1, -1]])
    equal(restored.loop_history_id, ids)
    equal(restored.loop_history_body_id, np.where(ids[..., None] >= 0, bars.EDGES, -1))
    for name in TRACES:
        expected = getattr(source, name).copy()
        expected[..., 2:, :] = 0
        expected[3, ..., 0, :] = 0
        equal(getattr(restored, name), expected)
    again = checkpoint.restore(graph, target, checkpoint.save(graph, restored))
    equal(again.loop_history_id, ids)


def test_enabled_tip_becomes_bridge_then_recloses():
    graph, source = _committed()
    _, target = _batch()
    target.loop_enabled[1, 1] = False
    opened = checkpoint.restore(graph, target, checkpoint.save(graph, source))
    equal(opened.loop_enabled[1], [True, False, True, False])
    equal(opened.loop_active[1], [True, False, False, False])
    equal(opened.loop_cycle[1], False)
    equal(opened.loop_history_id[1], [13, -1, -1, -1])
    target.loop_enabled[1, 1] = True
    closed = checkpoint.restore(graph, target, checkpoint.save(graph, opened))
    equal(closed.loop_active[1], [True, True, True, False])
    equal(closed.loop_history_id[1], [13, -1, -1, -1])
    for name in TRACES:
        equal(getattr(closed, name)[1, ..., 1:, :], 0)


@pytest.mark.parametrize('change', ['id', 'direction'])
def test_replaced_closure_cannot_claim_old_slot(change):
    graph, source = _committed()
    _, target = _batch()
    ids, ends = IDS.copy(), bars.EDGES.copy()
    if change == 'id':
        ids[2] = 77
    else:
        ends[2] = ends[2, ::-1]
    changed = schema.LoopModel(3, ends, ids, 1, 2)
    result = checkpoint.restore(changed, target, checkpoint.save(graph, source))
    equal(result.loop_active, target.loop_enabled)
    equal(result.loop_history_id[:, 2], -1)
    equal(result.loop_history_body_id[:, 2], -1)
    equal(result.loop_history_id[:, 3], [-1, -1, 55, 55])
    for name in TRACES:
        equal(getattr(result, name)[..., 2, :], 0)
        equal(getattr(result, name)[..., 3, :], getattr(source, name)[..., 3, :])


@pytest.mark.parametrize('change', ['id', 'direction', 'resident'])
def test_support_mismatch_is_atomic(change):
    graph, source = _committed()
    _, target = _batch()
    ids, ends = IDS.copy(), bars.EDGES.copy()
    if change == 'id':
        ids[1] = 12
    elif change == 'direction':
        ends[1] = ends[1, ::-1]
    else:
        target.loop_resident[-1, [1, 2]] = [False, True]
    changed = schema.LoopModel(3, ends, ids, 1, 2)
    before = target.loop_xpos.copy()
    with pytest.raises(ValueError, match='resident'):
        checkpoint.restore(changed, target, checkpoint.save(graph, source))
    equal(target.loop_xpos, before)
    equal(target.loop_history_id, -1)


def test_partial_repeated_source_is_private():
    graph, source = _committed()
    saved = checkpoint.save(graph, source)
    source.loop_xpos.fill(-1)
    _, target = _batch(PATHS[[3, 0, 3]])
    target.loop_response.fill(11)
    result = checkpoint.restore(graph, target, saved, src_ids=[3, 3], dst_ids=[2, 0])
    equal(result.loop_xpos[[2, 0]], saved['loop_xpos'][[3, 3]])
    for spec in schema.ADVANCE.state:
        actual = getattr(result, spec.name)
        original = getattr(target, spec.name)
        equal(actual[1], original[1])
        assert not np.shares_memory(actual, original)
    result.loop_impulse[0] = 0
    equal(result.loop_impulse[2], saved['loop_impulse'][3])
    assert np.all(result.loop_impulse[2] > 0)


@pytest.mark.parametrize('src,dst,error', [([0, 1], [2, 2], ValueError), ([0], [], ValueError),
                                          ([1, True], [0, 1], ValueError), ([4], [1], IndexError),
                                          ([0], [-1], IndexError)])
def test_bad_mapping(src, dst, error):
    graph, source = _committed()
    with pytest.raises(error):
        checkpoint.restore(graph, source, checkpoint.save(graph, source), src_ids=src, dst_ids=dst)


@pytest.mark.parametrize('field', ['loop_cycle', 'loop_active', 'loop_closure', 'loop_history_id',
                                   'loop_history_body_id', 'joint_id'])
def test_forged_archive(field):
    graph, source = _committed()
    saved = checkpoint.save(graph, source)
    array = saved[field]
    array.flat[0] = array.flat[1] if field == 'joint_id' else 1 - array.flat[0]
    with pytest.raises(ValueError):
        checkpoint.restore(graph, source, saved)


@pytest.mark.parametrize('field', ['loop_xquat', 'loop_position_history', 'loop_resident'])
def test_invalid_archive_layout(field):
    graph, source = _committed()
    saved = checkpoint.save(graph, source)
    saved[field] = saved[field].astype(np.int32) if field == 'loop_resident' else saved[field][:, :-1]
    with pytest.raises(ValueError, match=field):
        checkpoint.restore(graph, source, saved)


def test_bound_extension_does_not_restore_public_pose():
    graph, source = _committed()
    public = loader.put_model(loader.compile_source('<mujoco/>'))
    model = schema.attach(public, graph)
    inputs = {name: getattr(source, name) for name in schema.BINDING.reads}
    target = launcher.bind_batch(model, loader.make_data(public, 4, np.float32), **inputs)
    target.xpos.fill(9)
    target.xquat.fill(8)
    target.loop_xpos.fill(0)
    restored = checkpoint.restore(model, target, checkpoint.save(model, source))
    assert restored.xpos.shape != restored.loop_xpos.shape
    equal(restored.xpos, 9)
    equal(restored.xquat, 8)
    equal(restored.loop_xpos, source.loop_xpos)
    equal(restored.loop_xquat, source.loop_xquat)


@pytest.mark.parametrize('saved', [b'PK\x03\x04', 'supported.npz', object(), None])
def test_reject_what_is_not_a_checkpoint(saved):
    """The bytes of pbd_restart, a path or another tool's Snapshot object: ValueError, not TypeError."""
    graph, source = _committed()
    with pytest.raises(ValueError, match='arrays returned by save'):
        checkpoint.restore(graph, source, saved)


def test_reject_a_loop_edge_checkpoint():
    """The unprefixed fields of loop_edge_restart are another topic: refused by name."""
    graph, source = _committed()
    saved = checkpoint.save(graph, source)
    other = {name.removeprefix('loop_'): value for name, value in saved.items()}
    with pytest.raises(ValueError, match='unexpected supported loop checkpoint fields'):
        checkpoint.restore(graph, source, other)


def test_a_diverged_row_stays_in_its_row():
    """A row whose bodies went to NaN before the save comes back as NaN; the other rows as saved."""
    graph, source = _committed()
    for name in ('loop_xpos', 'loop_velocity'):
        getattr(source, name)[1] = np.nan
    saved = checkpoint.save(graph, source)
    restored = checkpoint.restore(graph, source, saved)
    for name in ('loop_xpos', 'loop_velocity'):
        assert np.isnan(getattr(restored, name)[1]).all(), name
        equal(getattr(restored, name)[[0, 2, 3]], saved[name][[0, 2, 3]])
