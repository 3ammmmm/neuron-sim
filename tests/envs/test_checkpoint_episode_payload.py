"""Checkpoint cuts through the Gym batch episode script, checked against per-ID C data."""

import json
from hashlib import sha256

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.checkpoint_episode_payload import EpisodeCheckpoint
from tests.support.cases.gym_batch_scenarios import FIELDS, Reset, episode_events, reference_frames, slide_model


def _adapter(model, ids, limit=3):
    batch = GymBatch(model, len(ids), fields=FIELDS, max_episode_steps=limit,
                     terminated=lambda state: state['qvel'][:, 0] > 0.0625,
                     reward=lambda state: state['qvel'][:, 1] - state['ctrl'][:, 1])
    return EpisodeCheckpoint(batch, env_ids=ids)


def _check_state(adapter, expected):
    state = adapter.batch.sim.read(*FIELDS)
    for name in FIELDS:
        np.testing.assert_array_equal(state[name], expected[name], strict=True, err_msg=name)


def _check_positions(adapter, ids, generations, tick, elapsed, ends):
    for index, (row, ticket) in enumerate(zip(adapter.positions, adapter.next_action, strict=True)):
        assert (row.env_id, row.generation, row.completed_frames) == (ids[index], generations[index], tick)
        assert row.elapsed_steps == elapsed[index]
        assert row.pending_reset == (index in ends)
        assert (row.end_step, row.terminated, row.truncated) == ends.get(index, (0, False, False))
        assert (ticket.env_id, ticket.episode, ticket.elapsed_steps) == (
            ids[index], generations[index], elapsed[index] + 1
        )


@pytest.mark.parametrize('count,seed,limit', [(1, 7, 1), (4, 11, 3), (7, 19, None), (9, 23, 2), (129, 1197, 3)])
def test_every_boundary(tmp_path, count, seed, limit):
    model = slide_model()
    ids = np.arange(count)[::-1] * 13 + 41
    direct = _adapter(model, ids, limit).batch
    adapter = _adapter(model, ids, limit)
    path = tmp_path / 'episode'
    generations = np.zeros(count, np.int64)
    ends = {}
    tick = 0
    for event, state, elapsed in reference_frames(model, count, episode_events(count, seed)):
        if isinstance(event, Reset):
            baseline = direct.reset(event.ids, **event.overrides)
            result = adapter.reset(event.ids, tickets=adapter.next_action, **event.overrides)
            for index in range(count) if event.ids is None else event.ids:
                generations[index] += 1
                ends.pop(index, None)
        else:
            tick += 1
            baseline = direct.step(event.copy())
            result = adapter.step(event.copy(), tickets=adapter.next_action)
            done = state['qvel'][:, 0] > 0.0625
            timeout = np.zeros(count, bool) if limit is None else elapsed >= limit
            np.testing.assert_array_equal(result[1], state['qvel'][:, 1] - event[:, 1], strict=True)
            np.testing.assert_array_equal(result[2], done, strict=True)
            np.testing.assert_array_equal(result[3], timeout, strict=True)
            fresh = []
            for index in np.flatnonzero(done | timeout):
                if index not in ends:
                    ends[index] = (elapsed[index], done[index], timeout[index])
                    fresh.append((ids[index], generations[index], *ends[index], False))
            assert result[-1]['ends'] == tuple(fresh)
        for actual, expected in zip(result[:-1], baseline[:-1], strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(result[0], np.column_stack((state['qpos'], state['qvel'])), strict=True)
        np.testing.assert_array_equal(result[-1]['elapsed_steps'], elapsed, strict=True)
        _check_positions(adapter, ids, generations, tick, elapsed, ends)
        _check_state(adapter, state)
        adapter.save(path)
        adapter = _adapter(model, ids, limit)
        adapter.restore(path)
        _check_positions(adapter, ids, generations, tick, elapsed, ends)
        _check_state(adapter, state)


def _step(adapter, values):
    action = np.zeros((len(values), 2), np.float32)
    action[:, 0] = values
    return adapter.step(action, tickets=adapter.next_action)


@pytest.mark.parametrize('value,limit,flags', [(1, None, (True, False)), (0, 1, (False, True)), (1, 1, (True, True))])
def test_first_end_survives_delayed_reset(tmp_path, value, limit, flags):
    adapter = _adapter(slide_model(), [51], limit)
    path = tmp_path / 'pending'
    assert _step(adapter, [value])[-1]['ends'] == ((51, 0, 1, *flags, False),)
    for tick in (2, 3):
        adapter.save(path)
        adapter.restore(path)
        assert _step(adapter, [1])[-1]['ends'] == ()
        _check_positions(adapter, [51], [0], tick, [tick], {0: (1, *flags)})
    adapter.reset(tickets=adapter.next_action, keyframe=0)
    adapter.save(path)
    adapter.restore(path)
    _check_positions(adapter, [51], [1], 3, [0], {})
    assert _step(adapter, [value])[-1]['ends'] == ((51, 1, 1, *flags, False),)


def test_partial_restore_reorders_and_preserves_unselected(tmp_path):
    model = slide_model()
    source = _adapter(model, [31, 47, 15], 2)
    _step(source, [1, 0, 0])
    source.reset([1], tickets=source.next_action)
    _step(source, [-1, 0, 0])
    path = tmp_path / 'mixed'
    source.save(path)
    target = _adapter(model, [15, 99, 47, 31], 2)
    _step(target, [0, 1, 1, 0])
    previous = target.next_action
    target.restore(path, selected=[True, False, True, True])
    assert previous[1] is target.next_action[1]
    assert [row.completed_frames for row in target.positions] == [2, 1, 2, 2]
    assert [row.elapsed_steps for row in target.positions] == [2, 1, 1, 2]
    assert [row.pending_reset for row in target.positions] == [True, True, False, True]
    assert [row.terminated for row in target.positions] == [False, True, False, True]
    assert [row.truncated for row in target.positions] == [True, False, False, False]
    state = target.batch.sim.read(*FIELDS)
    np.testing.assert_array_equal(state['time'], [0.25, 0.125, 0.125, 0.25])
    np.testing.assert_array_equal(state['qpos'][:, 0], [0, 1 / 64, 0, 1 / 64])
    assert _step(target, [0, 0, 1, 0])[-1]['ends'] == ((47, 1, 2, True, True, False),)


def test_independent_forks_and_duplicate_reset(tmp_path):
    model = slide_model()
    original, left, right = [_adapter(model, [18, 9]) for _ in range(3)]
    path = tmp_path / 'fork'
    _step(original, [1, 0])
    original.save(path)
    left.restore(path)
    right.restore(path)
    left.reset([0, 0], tickets=left.next_action, qpos=np.array([[2, 3], [4, 5]], np.float32))
    np.testing.assert_array_equal(left.batch.sim.read('qpos')['qpos'][0], [4, 5])
    _check_positions(left, [18, 9], [1, 0], 1, [0, 1], {})
    assert _step(left, [1, 0])[-1]['ends'] == ((18, 1, 1, True, False, False),)
    assert _step(right, [0, 1])[-1]['ends'] == ((9, 0, 2, True, False, False),)
    _check_positions(original, [18, 9], [0, 0], 1, [1, 1], {0: (1, True, False)})
    for branch in (left, right):
        branch.restore(path)
        np.testing.assert_array_equal(branch.batch.sim.read('qpos')['qpos'], [[1 / 64, 0], [0, 0]])
        _check_positions(branch, [18, 9], [0, 0], 1, [1, 1], {0: (1, True, False)})


def test_restore_never_drives_batch(tmp_path, monkeypatch):
    adapter = _adapter(slide_model(), [21, 13])
    _step(adapter, [1, 0])
    path = tmp_path / 'quiet'
    adapter.save(path)
    adapter.reset([0], tickets=adapter.next_action)

    def unexpected(*args, **kwargs):
        pytest.fail('implicit step, reset or callback')

    for owner in (adapter.batch, adapter.batch.sim):
        for name in ('step', 'reset'):
            monkeypatch.setattr(owner, name, unexpected)
    monkeypatch.setattr(adapter.batch, '_observe', unexpected)
    tickets = adapter.next_action
    adapter.restore(path, selected=[False, False])
    assert adapter.next_action == tickets
    _check_positions(adapter, [21, 13], [1, 0], 1, [0, 1], {})
    adapter.restore(path)
    _check_positions(adapter, [21, 13], [0, 0], 1, [1, 1], {0: (1, True, False)})


@pytest.mark.parametrize('field,value', [
    ('end_step', 0), ('terminated', False), ('truncated', True), ('generation', -1),
    ('elapsed_steps', 2), ('completed_frames', False), ('env_id', 15),
])
def test_reject_inconsistent_episode_metadata(tmp_path, field, value):
    adapter = _adapter(slide_model(), [21])
    _step(adapter, [1])
    path = tmp_path / 'invalid'
    adapter.save(path)
    line, _, state = path.read_bytes()[32:].partition(b'\n')
    header = json.loads(line)
    header['rows'][0][field] = value
    payload = json.dumps(header).encode() + b'\n' + state
    path.write_bytes(sha256(payload).digest() + payload)
    adapter.reset(tickets=adapter.next_action)
    with pytest.raises(ValueError):
        adapter.restore(path, selected=[False] if field == 'env_id' else None)
    _check_positions(adapter, [21], [1], 1, [0], {})


@pytest.mark.parametrize('operation', ['reset', 'advance', 'restore', 'fork', 'reorder'])
def test_reject_wrong_owner_before_write(tmp_path, operation):
    model = slide_model()
    adapter = _adapter(model, [7, 3])
    path = tmp_path / 'owner'
    adapter.save(path)
    stale = adapter.next_action
    if operation == 'reset':
        adapter.reset([1], tickets=stale)
    elif operation == 'advance':
        _step(adapter, [1, 0])
    elif operation == 'restore':
        adapter.restore(path)
    elif operation == 'fork':
        adapter = _adapter(model, [7, 3])
        adapter.restore(path)
    else:
        stale = stale[::-1]
    state = adapter.batch.sim.read(*FIELDS)
    tickets = adapter.next_action
    with pytest.raises(ValueError, match='stale'):
        adapter.step(np.ones((2, 2), np.float32), tickets=stale)
    with pytest.raises(ValueError, match='stale'):
        adapter.reset([1], tickets=stale)
    assert tickets == adapter.next_action
    _check_state(adapter, state)


@pytest.mark.parametrize('failure', ['checksum', 'limit', 'identity', 'mask', 'inner', 'model'])
def test_restore_failure_is_atomic(tmp_path, failure):
    model = slide_model()
    source = _adapter(model, [9, 8])
    _step(source, [1, 0])
    path = tmp_path / 'reject'
    source.save(path)
    if failure == 'model':
        model.opt.timestep *= 2
    target = _adapter(model, [8, 10 if failure == 'identity' else 9], 2 if failure == 'limit' else 3)
    _step(target, [0, 1])
    before = target.batch.sim.read(*FIELDS)
    positions, tickets = target.positions, target.next_action
    if failure in ('checksum', 'inner'):
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        if failure == 'inner':
            data[:32] = sha256(data[32:]).digest()
        path.write_bytes(data)
    with pytest.raises(ValueError):
        target.restore(path, selected=[1, 0] if failure == 'mask' else None)
    assert target.positions == positions and target.next_action == tickets
    _check_state(target, before)
    assert _step(target, [1, 0])[-1]['ends'][0].env_id == 8


def test_autoreset_batch_is_refused():
    # GymBatch(autoreset=True) restarts rows inside its own step; the episode counters would not see it.
    from neuron_sim.errors import InvalidArgumentError

    batch = GymBatch(slide_model(), 2, fields=FIELDS, max_episode_steps=3, autoreset=True)
    with pytest.raises(InvalidArgumentError, match='autoreset=False'):
        EpisodeCheckpoint(batch)
    assert EpisodeCheckpoint(GymBatch(slide_model(), 2, fields=FIELDS, max_episode_steps=3)).positions
