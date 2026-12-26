"""Checkpoint ownership examples with two triangles meeting only at body 0."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.constraint.maximal.loop_edge_restart import restore, save
from neuron_sim.constraint.maximal.maximal_loop_step.static import BINDING, HISTORY, STATE, LoopModel, make_data
from neuron_sim.constraint.maximal.maximal_loop_step.reference import run

MODEL = LoopModel(6, [[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0], [4, 5]],
                  [10, 30, 50, 20, 40, 2147483647, 0], 1, 2)
BOTH = [1, 1, 1, 1, 1, 1, 0]
FIRST = [1, 1, 1, 0, 0, 0, 0]
SECOND = [0, 0, 0, 1, 1, 1, 0]
OPEN = [0] * 7


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _data(dtype, count=1, model=MODEL):
    data = make_data(model, count, dtype)
    data.enabled[:] = True
    data.inv_mass[:] = 1
    data.xpos[..., 0] = np.arange(count)[:, None] * 10 + np.arange(model.nbody)
    data.velocity[..., 1] = -data.xpos[..., 0]
    data.omega[..., 2] = 3
    return data


def _committed(dtype, count=1, model=MODEL):
    data = run(model, _data(dtype, count, model))
    for offset, name in enumerate(('position_history', 'velocity_history', 'impulse'), 1):
        trace = getattr(data, name)
        trace[:] = (offset * 100000 + np.arange(trace.size).reshape(trace.shape))
        trace *= data.active.reshape((count,) + (1,) * (trace.ndim - 3) + (model.nlink, 1))
    return data


def _identity(data, row, active, valid, model=MODEL):
    assert_array_equal(data.active[row], active)
    assert_array_equal(data.history_id[row], np.where(valid, model.joint_id, -1))
    assert_array_equal(data.history_body_id[row], np.where(np.asarray(valid)[:, None], model.body_id, -1))
    for name in ('position_history', 'velocity_history', 'impulse'):
        assert_array_equal(getattr(data, name)[row][..., ~np.asarray(valid, bool), :], 0)


def test_disk_roundtrip_reordered(tmp_path, dtype):
    data = _committed(dtype, 7)
    order = [5, 2, 6, 3, 0, 4, 1]
    model = replace(MODEL, body_id=MODEL.body_id[order], joint_id=MODEL.joint_id[order])
    saved = save(MODEL, data)
    assert set(saved) == set(STATE + HISTORY + ('enabled', 'sizes', 'body_id', 'joint_id'))
    path = tmp_path / 'loop.npz'
    np.savez(path, **saved)
    target = _data(dtype, 7, model)
    target.response[:] = 29
    target.fixed[:, 3] = True
    target.local_anchor[:] = 17
    with np.load(path, allow_pickle=False) as checkpoint:
        result = restore(model, target, checkpoint)
    for name in STATE:
        assert_array_equal(getattr(result, name), getattr(data, name))
    for name in HISTORY:
        axis = 2 if name in ('position_history', 'velocity_history') else 1
        assert_array_equal(getattr(result, name), np.take(getattr(data, name), order, axis))
    for name in set(BINDING.reads) - set(STATE):
        assert_array_equal(getattr(result, name), getattr(target, name))
    assert_array_equal(result.response, 0)
    assert_array_equal(result.no_response, True)
    assert_array_equal(result.closure[0], [1, 1, 0, 0, 0, 0, 0])


def test_open_archive_and_reclose(dtype):
    target = _data(dtype)
    target.enabled[:, [2, 5]] = False
    opened = run(MODEL, target)
    saved = save(MODEL, opened)
    cold = restore(MODEL, _committed(dtype), saved)
    _identity(cold, 0, BOTH, OPEN)
    assert_array_equal(cold.closure[0], [0, 0, 1, 0, 0, 1, 0])
    again = restore(MODEL, _data(dtype), save(MODEL, cold))
    _identity(again, 0, BOTH, OPEN)
    resumed = run(MODEL, again)
    _identity(resumed, 0, BOTH, BOTH)
    assert_array_equal(resumed.position_history[0, 0, :, 0], [1, 1, -2, 3, 1, -4, 0])
    assert_array_equal(resumed.velocity_history[0, 0, :, 1], [-1, -1, 2, -3, -1, 4, 0])


def test_shared_body_switch_and_resume(dtype):
    source = _committed(dtype, 4)
    target = _data(dtype, 4)
    target.enabled[0, 1] = False
    target.enabled[1, 5] = False
    target.enabled[2, [0, 4]] = False
    target.enabled[3, 6] = False
    target.fixed[:] = True
    result = restore(MODEL, target, save(MODEL, source))
    resumed = run(MODEL, result)
    for row, mask in enumerate([SECOND, FIRST, OPEN, BOTH]):
        _identity(result, row, mask, mask)
        _identity(resumed, row, mask, mask)
        expected = [0, 0, mask[2], 0, 0, mask[5], 0]
        assert_array_equal(result.closure[row], expected)
        assert_array_equal(resumed.closure[row], expected)
        assert_array_equal(result.impulse[row], source.impulse[row] * np.array(mask)[:, None])
        assert_array_equal(resumed.impulse[row], 0)
        assert_array_equal(resumed.xpos[row], source.xpos[row])
        assert_array_equal(resumed.velocity[row], source.velocity[row])


@pytest.mark.parametrize('change', ['id', 'reverse', 'endpoints', 'delete'])
def test_replacement_invalidates_whole_cycle_only(change, dtype):
    source = _committed(dtype)
    ids, ends = MODEL.joint_id.copy(), MODEL.body_id.copy()
    if change == 'id':
        ids[0] = 11
    elif change == 'reverse':
        ends[0] = [1, 0]
    elif change == 'endpoints':
        ends[0] = [1, 2]
    else:
        ids, ends = ids[1:], ends[1:]
    model = replace(MODEL, joint_id=ids, body_id=ends)
    result = restore(model, _data(dtype, model=model), save(MODEL, source))
    active = {'delete': SECOND[1:], 'endpoints': [1, 1, 0, 1, 1, 1, 0]}.get(change, BOTH)
    valid = SECOND[1:] if change == 'delete' else SECOND
    _identity(result, 0, active, valid, model)
    assert_array_equal(result.velocity_history[:, :, -4:-1], source.velocity_history[:, :, 3:6])
    _identity(run(model, result), 0, active, active, model)


def test_shared_edge_loses_one_owner(dtype):
    model = LoopModel(4, [[0, 1], [1, 2], [0, 3], [2, 0], [3, 1]], [1, 2, 3, 4, 5], 1, 2)
    source = _committed(dtype, model=model)
    target = _data(dtype, model=model)
    target.enabled[0, 4] = False
    result = restore(model, target, save(model, source))
    _identity(result, 0, [1, 1, 0, 1, 0], [0, 1, 0, 1, 0], model)
    assert_array_equal(result.impulse[0, [1, 3]], source.impulse[0, [1, 3]])


def test_partial_mapping_is_private(dtype):
    source = _committed(dtype, 129)
    target = _data(dtype, 7)
    target.enabled[1, 2] = False
    target.response[:] = 66
    target.impulse[:] = 55
    saved = save(MODEL, source)
    source.xpos[:] = -100
    result = restore(MODEL, target, saved, src_ids=[128, 127, 128], dst_ids=[1, 0, 6])
    for name in BINDING.reads + BINDING.writes:
        actual = getattr(result, name)
        assert not np.shares_memory(actual, getattr(target, name))
        assert_array_equal(actual[2:6], getattr(target, name)[2:6])
        if name in saved:
            assert not np.shares_memory(actual, saved[name])
    assert_array_equal(result.xpos[[1, 0, 6]], saved['xpos'][[128, 127, 128]])
    _identity(result, 1, SECOND, SECOND)
    assert_array_equal(result.impulse[1, 3:6], result.impulse[6, 3:6])
    assert_array_equal(result.impulse[0], source.impulse[127])
    assert_array_equal(target.impulse, 55)


def test_swap_mixed_archives_uses_source_and_target_graphs(dtype):
    data = _data(dtype, 3)
    data.enabled[0, 2] = False
    data.enabled[1, 5] = False
    source = run(MODEL, data)
    saved = save(MODEL, source)
    result = restore(MODEL, source, saved, src_ids=[0, 1, 2], dst_ids=[1, 2, 0])
    _identity(result, 0, SECOND, SECOND)
    _identity(result, 1, FIRST, OPEN)
    _identity(result, 2, BOTH, FIRST)
    assert_array_equal(result.enabled, data.enabled)
    assert_array_equal(result.xpos, source.xpos[[2, 0, 1]])
    assert_array_equal(result.position_history[0, 0, 3:6, 0], [3, 1, -4])
    assert_array_equal(result.velocity_history[2, 0, :3, 1], [-1, -1, 2])
    resumed = run(MODEL, result)
    for row, mask in enumerate([SECOND, FIRST, BOTH]):
        _identity(resumed, row, mask, mask)


def test_parallel_edges_cold_start_closed_form(dtype):
    model = LoopModel(2, [[0, 1], [0, 1]], [91, 4], 1, 1)
    initial = _data(dtype, model=model)
    initial.enabled[0, 0] = False
    saved = save(model, run(model, initial))
    restored = restore(model, _data(dtype, model=model), saved)
    resumed = run(model, restored)
    assert_array_equal(resumed.closure, [[True, False]])
    actual = np.stack((resumed.xpos[0, :, 0], resumed.velocity[0, :, 1], resumed.impulse[0, :, 1]))
    expected = np.array([[0.5, 0.5], [-0.5, -0.5], [0, 0.5]])
    ratio = np.max(abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected))))
    assert ratio <= 1


def test_empty_graph_and_mapping(dtype):
    model = LoopModel(2, np.empty((0, 2), int), np.empty(0, int), 0, 0)
    source = _data(dtype, model=model)
    target = make_data(model, 1, dtype)
    saved = save(model, source)
    assert_array_equal(restore(model, target, saved, dst_ids=[]).xpos, target.xpos)
    result = restore(model, target, saved)
    assert_array_equal(result.velocity, source.velocity)
    assert result.position_history.shape == (1, 1, 0, 3)


@pytest.mark.parametrize('field', ['history_id', 'history_body_id', 'active', 'closure'])
def test_reject_forged_ownership(field):
    data = _committed(np.float32)
    saved = save(MODEL, data)
    saved[field][0, 0] = saved[field][0, 1] if field.startswith('history') else not saved[field][0, 0]
    with pytest.raises(ValueError):
        restore(MODEL, data, saved)
    with pytest.raises(ValueError):
        save(MODEL, data.replace(**{field: saved[field]}))


def test_same_slot_different_edge_cannot_claim_history():
    data = _committed(np.float32)
    ids = MODEL.joint_id.copy()
    ids[0] = 11
    replacement = replace(MODEL, joint_id=ids)
    with pytest.raises(ValueError, match='identity'):
        save(replacement, data)
    saved = save(MODEL, data)
    saved['joint_id'][0] = 11
    with pytest.raises(ValueError, match='identity'):
        restore(replacement, data, saved)


@pytest.mark.parametrize('src,dst,error', [([0, 1], [1, 1], ValueError), ([0], [], ValueError),
                                           ([True], [1], ValueError), ([0], [-1], IndexError),
                                           ([2], [0], IndexError), ([0.0], [1], ValueError)])
def test_bad_mapping_is_atomic(src, dst, error):
    data = _committed(np.float64, 2)
    saved = save(MODEL, data)
    with pytest.raises(error):
        restore(MODEL, data, saved, src_ids=src, dst_ids=dst)
    for name in STATE + HISTORY:
        assert_array_equal(getattr(data, name), saved[name])


def test_reject_incompatible_layout():
    saved = save(MODEL, _committed(np.float32))
    with pytest.raises(ValueError):
        restore(MODEL, _data(np.float64), saved)
    model = replace(MODEL, velocity_iterations=1)
    with pytest.raises(ValueError):
        restore(model, _data(np.float32, model=model), saved)
    with pytest.raises(ValueError):
        restore(MODEL, _data(np.float32), dict(saved, response=np.zeros(1)))


@pytest.mark.parametrize('saved', [b'PK\x03\x04', 'loop.npz', object(), None])
def test_reject_what_is_not_a_checkpoint(saved):
    """The bytes of pbd_restart, a path or another tool's Snapshot object: ValueError, not TypeError."""
    with pytest.raises(ValueError, match='arrays returned by save'):
        restore(MODEL, _data(np.float64), saved)


def test_reject_another_topic_and_lists():
    data = _committed(np.float64)
    saved = save(MODEL, data)
    closed = {'loop_' + name: value for name, value in saved.items() if name in STATE + HISTORY + ('enabled',)}
    with pytest.raises(ValueError, match='unexpected loop checkpoint fields'):
        restore(MODEL, data, dict(closed, sizes=saved['sizes'], joint_id=saved['joint_id'], body_id=saved['body_id']))
    with pytest.raises(ValueError, match='not arrays'):
        restore(MODEL, data, dict(saved, sizes=saved['sizes'].tolist()))


def test_a_diverged_row_stays_in_its_row():
    """A row whose bodies went to NaN before the save comes back as NaN; the other row as saved."""
    data = _committed(np.float64, 2)
    for name in STATE:
        getattr(data, name)[0] = np.nan
    saved = save(MODEL, data)
    result = restore(MODEL, _data(np.float64, 2), saved)
    for name in STATE:
        assert np.isnan(getattr(result, name)[0]).all(), name
        assert_array_equal(getattr(result, name)[1], saved[name][1], err_msg=name)
