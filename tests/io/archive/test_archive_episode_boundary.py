from io import BytesIO

import numpy as np
import pytest

from neuron_sim.io.archive.archive_episode_boundary import EpisodeBoundary


def _event(record):
    if record is None:
        return None
    return (record['env_id'], record['generation'], record['step'], record['terminated'], record['truncated'],
            record['pending_reset'], record['delivered'], record['observation'].tobytes())


def _run(dtype, size, cut):
    initial = np.arange(size * 2, dtype=dtype).reshape(size, 2)
    batch = EpisodeBoundary(initial)
    ids = np.arange(size)[::-1]
    owners = np.zeros(size, dtype=np.int64)
    off = np.zeros(size, dtype=bool)
    terminal = ids % 4 < 2
    timeout = ids % 4 == 2
    timeout[ids % 4 == 0] = True
    ended = terminal | timeout
    log = []

    def checkpoint(phase):
        nonlocal batch
        if phase == cut:
            stream = BytesIO()
            np.savez(stream, **batch.save())
            stream.seek(0)
            batch = EpisodeBoundary(np.full_like(initial, -100))
            with np.load(stream, allow_pickle=False) as state:
                assert batch.restore(state).all()
        log.append([_event(row) for row in batch.save()['current']])

    log.append(batch.commit(ids, owners, initial[ids] + 10, off, off).tolist())
    checkpoint('live')
    log.append(batch.commit(ids, owners, initial[ids] + 20, terminal, timeout).tolist())
    checkpoint('ended')
    log.append(batch.commit(ids, owners, initial[ids] + 30, off, off).tolist())
    log.append([_event(batch.claim_final(row, 0)) for row in ids])
    checkpoint('delivered')
    log.append(batch.reset(ids, owners, initial[ids] + 40).tolist())
    checkpoint('reset')
    log.append([_event(batch.claim_final(row, 0)) for row in ids])
    log.append(batch.commit(ids, owners, initial[ids] + 50, off, off).tolist())
    log.append(batch.commit(ids, ended.astype(int), initial[ids] + 60, ~off, off).tolist())
    log.append([_event(batch.claim_final(row, int(done))) for row, done in zip(ids, ended, strict=True)])
    return log


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('cut', ['live', 'ended', 'delivered', 'reset'])
def test_event_log(dtype, size, cut):
    expected = []
    for row in range(size):
        terminal = row % 4 in (0, 1)
        timeout = row % 4 in (0, 2)
        done = row % 4 != 3

        def event(offset, step, generation=0, term=False, trunc=False, delivered=False, env=row):
            value = np.array([2 * env + offset, 2 * env + offset + 1], dtype=dtype)
            return env, generation, step, term, trunc, term or trunc, delivered, value.tobytes()

        final = event(20, 2, 0, terminal, timeout, True) if done else None
        expected.append((
            True, event(10, 1), True, event(20, 2, 0, terminal, timeout),
            not done, final, final or event(30, 3), done,
            event(40, 0, 1) if done else event(30, 3), None, not done, True,
            event(60, 1 if done else 5, int(done), True, False, True),
        ))
    continuous = _run(dtype, size, None)
    for index, events in enumerate(zip(*expected, strict=True)):
        order = events if index in (1, 3, 6, 8) else events[::-1]
        assert continuous[index] == list(order)
    assert _run(dtype, size, cut) == continuous


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('tail', [(), (2, 3), (0,)])
def test_outstanding_generations(dtype, tail):
    initial = np.zeros((1, *tail), dtype=dtype)
    batch = EpisodeBoundary(initial)
    for generation in range(3):
        value = initial + generation + 1
        assert batch.commit([0], [generation], value, [generation != 1], [generation != 0])[0]
        value.fill(-5)
        assert batch.reset([0], [generation], initial - generation)[0]
    state = batch.save()
    batch.claim_final(0, 1)
    restored = EpisodeBoundary(initial)
    restored.restore(state)
    state['backlog']['observation'].fill(99)
    for generation in (1, 0, 2):
        record = restored.claim_final(0, generation)
        assert _event(record) == (0, generation, 1, generation != 1, generation != 0, True, True,
                                  (initial + generation + 1).tobytes())
        assert restored.claim_final(0, generation) is None
        next_batch = EpisodeBoundary(initial)
        next_batch.restore(restored.save())
        restored = next_batch
        assert restored.claim_final(0, generation) is None
    assert _event(restored.save()['current'][0]) == (0, 3, 0, False, False, False, False, (initial - 2).tobytes())


def test_partial_restore_mixed_owners_and_backlogs():
    initial = np.arange(129, dtype=np.float32)
    source = EpisodeBoundary(initial)
    ids = [128, 0, 127, 3]
    source.commit(ids, [0] * 4, initial[ids] + 10, [True] * 4, [False] * 4)
    source.reset([128, 127], [0, 0], initial[[128, 127]] + 20)
    source.claim_final(3, 0)
    target = EpisodeBoundary(-initial)
    target.commit([127, 0], [0, 0], initial[[127, 0]] - 30, [False, False], [True, True])
    target.reset([127, 0], [0, 0], initial[[127, 0]] - 40)
    before = target.save()['current']
    assert target.restore(source.save(), [3, 0, 128]).tolist() == [True, False, True]
    current = target.save()['current']
    untouched = np.delete(np.arange(129), [3, 128])
    assert current[untouched].tobytes() == before[untouched].tobytes()
    assert target.claim_final(3, 0) is None
    for owner, value in [(128, 138), (127, 97), (0, -30)]:
        assert target.claim_final(owner, 0)['observation'] == value
    assert target.reset([3, 128], [0, 0], initial[[3, 128]]).tolist() == [True, False]
    assert target.commit(ids, [1] * 4, initial[ids], [False] * 4, [False] * 4).all()


@pytest.mark.parametrize('cut', ['live', 'ended', 'delivered', 'reset'])
def test_partial_continuation(cut):
    initial = np.arange(7, dtype=np.float32)
    ids = [6, 2]
    source = EpisodeBoundary(initial)
    source.commit(ids, [0, 0], initial[ids] + 10, [False, False], [False, False])
    if cut != 'live':
        source.commit(ids, [0, 0], initial[ids] + 20, [True, False], [False, True])
    if cut in ('delivered', 'reset'):
        assert source.claim_final(2, 0)['observation'] == 22
    if cut == 'reset':
        source.reset(ids, [0, 0], initial[ids] + 30)

    target = EpisodeBoundary(-initial)
    target.commit([4], [0], initial[4:5] + 50, [True], [True])
    target.reset([4], [0], initial[4:5] + 60)
    assert target.restore(source.save(), [2, 6]).all()

    def resume(batch):
        events = []
        if cut == 'live':
            events.append(batch.commit(ids, [0, 0], initial[ids] + 20, [True, False], [False, True]).tolist())
        events.extend(_event(batch.claim_final(owner, 0)) for owner in ids)
        events.append(batch.reset(ids, [0, 0], initial[ids] + 30).tolist())
        events.append(batch.commit(ids, [1, 1], initial[ids] + 40, [True, True], [False, True]).tolist())
        events.extend(_event(batch.claim_final(owner, 1)) for owner in ids)
        return events

    assert resume(target) == resume(source)
    assert target.claim_final(4, 0)['observation'] == 54
    assert target.save()['current']['observation'].tolist() == [0, -1, 42, -3, 64, -5, 46]


def test_empty_selection_and_detached_finals():
    initial = np.array([[np.nan, -0., np.inf]], dtype=np.float32)
    batch = EpisodeBoundary(initial)
    batch.commit([0], [0], initial, [True], [False])
    saved = batch.save()
    claimed = batch.claim_final(0, 0)
    claimed['observation'].fill(5)
    assert not batch.restore(saved, []).size
    assert batch.claim_final(0, 0) is None
    assert batch.save()['current']['observation'].tobytes() == initial.tobytes()
    assert saved['current']['observation'].tobytes() == initial.tobytes()
    assert not saved['current']['delivered'][0]


def test_reloading_old_checkpoint_cannot_reopen_delivery():
    initial = np.array([1.0])
    batch = EpisodeBoundary(initial)
    batch.commit([0], [0], initial + 1, [True], [True])
    ended = batch.save()
    peer = EpisodeBoundary(initial)
    peer.restore(ended)
    peer.reset([0], [0], initial + 2)
    reset = peer.save()
    assert batch.claim_final(0, 0)['observation'] == 2
    batch.restore(ended)
    assert batch.claim_final(0, 0) is None
    batch.restore(reset)
    assert batch.claim_final(0, 0) is None
    assert not batch.restore(ended)[0]
    batch.commit([0], [1], initial + 3, [False], [True])
    assert not batch.restore(reset)[0]
    assert batch.claim_final(0, 1)['observation'] == 4
    assert peer.claim_final(0, 0)['observation'] == 2
    peer.restore(reset)
    assert peer.claim_final(0, 0) is None


@pytest.mark.parametrize('bad', ['duplicate', 'range', 'precision', 'flags', 'identity', 'backlog'])
def test_invalid_restore_is_atomic(bad):
    initial = np.array([1., 2.])
    source = EpisodeBoundary(initial)
    source.commit([1], [0], initial[:1], [True], [False])
    source.reset([1], [0], initial[:1])
    state = source.save()
    ids = [0, 1]
    if bad == 'duplicate':
        ids = [1, 1]
    elif bad == 'range':
        ids = [1, 2]
    elif bad == 'precision':
        state = EpisodeBoundary(initial.astype(np.float32)).save()
    elif bad == 'flags':
        state['current']['pending_reset'][1] = True
    elif bad == 'identity':
        state['current']['env_id'][1] = 0
    else:
        state['backlog'] = np.repeat(state['backlog'], 2)
    target = EpisodeBoundary(-initial)
    before = target.save()
    with pytest.raises(ValueError):
        target.restore(state, ids)
    for key, values in target.save().items():
        assert values.tobytes() == before[key].tobytes()
