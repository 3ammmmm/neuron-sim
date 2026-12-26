"""Replay complete snapshot histories through the reference, NKI and physical-memory trn2 BIR."""

import numpy as np
import pytest

from neuron_sim.io.state.view_snapshot_publish import reference as numpy_ref
from neuron_sim.io.state.view_snapshot_publish.reference import Candidate, ViewSnapshotPublisher
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def publisher(request, tmp_path_factory):
    from neuron_sim.io.state.view_snapshot_publish import kernel as device

    programs = {}

    def create(nenv, widths=(3, 1, 7), required=('velocity', 'position')):
        fields = {name: np.empty((nenv, width), np.float32)
                  for name, width in zip(('position', 'clock', 'velocity'), widths, strict=True)}
        actual = device.ViewSnapshotPublisher(fields, required)
        expected = numpy_ref.ViewSnapshotPublisher(fields, required)
        if request.param == 'trn2':
            layout = widths, required
            if layout not in programs:
                folder = tmp_path_factory.mktemp('snapshot')
                initial, replay = compile_replay(actual.kernel, actual._data, folder)
                for name, output in zip(actual.kernel.writes, initial, strict=True):
                    want = getattr(actual._data, name)
                    np.testing.assert_array_equal(output.reshape(128, -1)[:1], want[:1].reshape(1, -1))
                programs[layout] = replay
            actual.kernel.simulate_batch = programs[layout]
        return History(fields, actual, expected)

    return create


def same(actual, expected):
    if expected.dtype == np.float32:
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)


class History:
    def __init__(self, fields, actual, expected):
        self.fields = fields
        self.actual = actual
        self.expected = expected
        self.rows = np.arange(len(actual.front))
        self.rng = np.random.default_rng(147)

    def events(self, frame, generation=0, complete=True, names=None):
        def batch(value, dtype):
            return np.broadcast_to(np.asarray(value, dtype), self.rows.shape).copy()

        return {name: numpy_ref.Candidate(self.rng.standard_normal(self.fields[name].shape, dtype=np.float32),
                                          batch(frame, np.int64), batch(generation, np.int64), batch(complete, bool))
                for name in (self.fields if names is None else names)}

    def step(self, candidates, reset=()):
        from neuron_sim.io.state.view_snapshot_publish import kernel as device

        actual, expected = self.actual, self.expected
        committed = actual.publish(candidates, reset_ids=reset)
        same(committed, expected.publish(candidates, reset_ids=reset))
        for attr in ('generation', 'frame', 'front'):
            same(getattr(actual, attr), getattr(expected, attr))
        for records, reference in zip(actual.read(), expected.read(), strict=True):
            assert records.keys() == reference.keys()
            for name in reference:
                same(records[name], reference[name])
        for name, (index, part) in actual._layout.items():
            same(actual.buffers[name], expected.buffers[name])
            same(actual.valid[name], expected.valid[name])
            same(actual._data.pending[:, part], expected._pending[name])
            same(device._unpack(actual._data.frames[:, index]), expected._frames[name])
        return committed


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_continuous_and_reuse(publisher, nenv):
    history = publisher(nenv)
    for frame in range(4):
        updates = history.events(frame + history.rows)
        updates['clock'].complete[:] = (frame + history.rows) % 3 != 0
        assert history.step(updates).all()


def test_interleaved(publisher):
    history = publisher(7)
    history.step(history.events(1))
    early = history.events(4, names=['position'])
    assert not history.step(early).any()
    early['position'].value.fill(-10)
    history.step(history.events([3, 4, 5, 4, 3, 5, 4], names=['velocity']))
    history.step(history.events(4, names=['velocity']))
    history.step(history.events(5, names=['position']))


def test_incomplete_and_missing(publisher):
    history = publisher(129)
    history.step(history.events(9))
    updates = history.events(10)
    updates['position'].complete[:] = history.rows % 2 == 0
    updates['velocity'].complete[:] = history.rows % 3 == 0
    history.step(updates)
    assert not history.step({}).any()
    history.step(history.events(10, names=['velocity']))
    history.step(history.events(10, names=['position']))


def test_stale_and_nonfinite(publisher):
    history = publisher(7)
    history.step(history.events(7))
    history.step(history.events(8))
    stale = history.events([8, 7, -1, -2, 6, -(2**63), 0])
    for event in stale.values():
        event.value[:] = np.nan
    assert not history.step(stale).any()
    fresh = history.events(9)
    fresh['velocity'].value[:, :4] = [np.inf, -np.inf, np.nan, -0.]
    history.step(fresh)
    assert not history.step(history.events(9)).any()


def test_reset_and_generation(publisher):
    history = publisher(129)
    history.step(history.events(5))
    history.step(history.events(6, names=['velocity']))
    reset = [0, 2, 2, 42, 127, 128]
    updates = history.events(6, names=['position'])
    updates['position'].generation[2] = 1
    history.step(updates, reset)
    history.step(history.events(6, 1, names=['velocity']))
    history.step(history.events(0, 2), [0, 128])
    history.step(history.events(7, 1), [3, 4, 127])


def test_optional_ahead_and_late(publisher):
    history = publisher(7)
    history.step(history.events(3, names=['clock']))
    for frame in (1, 2, 3, 4):
        history.step(history.events(frame, names=['position', 'velocity']))
        assert not history.step(history.events(frame, names=['clock'])).any()
    values, bits = history.actual.read()
    values['velocity'].fill(20)
    bits['position'].fill(False)
    history.step({})


def test_signed_tags_and_zero_width(publisher):
    history = publisher(7, (0, 1, 4), ('clock', 'position', 'velocity'))
    frame = np.array([2**16, 2**24, 2**32, 2**48, 2**53 + 1, 2**62, 2**63 - 1], np.int64)
    history.step(history.events(frame - 1))
    history.step(history.events(frame, names=['clock']))
    history.step(history.events(frame, names=['velocity']))
    history.step(history.events(frame, 2**48, names=['position']))
    assert history.step(history.events(frame, names=['position'])).all()


@pytest.mark.simulator
def test_generation_carry(publisher):
    from neuron_sim.io.state.view_snapshot_publish import kernel as device

    history = publisher(7)
    generation = np.array([0, 1, 65535, 2**32 - 1, 2**48 - 1, 2**53, 2**63 - 2], np.int64)
    history.expected.generation[:] = generation
    history.actual._data.header[:, :4] = device._words(generation)
    history.actual._expose()
    assert history.step(history.events(0, generation + 1), history.rows).all()
    with pytest.raises(OverflowError):
        history.actual.publish({}, reset_ids=[6])
    history.step({})


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def templates(nenv, dtype):
    return {name: np.empty((nenv, width), dtype) for name, width in [('qpos', 4), ('qvel', 2), ('time', 1)]}


def event(field, frame, generation=0, complete=True, offset=0):
    values = np.arange(field.size, dtype=field.dtype).reshape(field.shape) + offset
    return Candidate(
        values,
        np.full(len(field), frame, np.int64),
        np.full(len(field), generation, np.int64),
        np.full(len(field), complete, bool),
    )


class Transactions:
    """One environment's inbox by frame and chronological commit log."""

    def __init__(self):
        self.generation = 0
        self.inbox = {}
        self.history = []

    def step(self, row, updates, reset):
        if reset:
            self.generation += 1
            self.inbox.clear()
            self.history.clear()
        last = self.history[-1][0] if self.history else -1
        for name, candidate in updates.items():
            frame = int(candidate.frame[row])
            if candidate.complete[row] and candidate.generation[row] == self.generation and frame > last:
                self.inbox.setdefault(frame, {}).setdefault(name, candidate.value[row].copy())
        newest = {max((key for key, fields in self.inbox.items() if name in fields), default=-1)
                  for name in ('qpos', 'qvel')}
        if len(newest) != 1 or -1 in newest:
            return False
        frame = newest.pop()
        snapshot = self.inbox[frame].copy()
        if any(key > frame and 'time' in fields for key, fields in self.inbox.items()):
            snapshot.pop('time', None)
        self.history.append((frame, snapshot))
        self.inbox = {key: fields for key, fields in self.inbox.items() if key > frame}
        return True


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_transaction_log(dtype, nenv):
    fields = templates(nenv, dtype)
    publisher = ViewSnapshotPublisher(fields, ('qvel', 'qpos'))
    logs = [Transactions() for _ in range(nenv)]
    rows = np.arange(nenv)
    for tick in range(24):
        reset = [nenv - 1] if tick in (7, 8, 19) else rows[::3] if tick == 13 else []
        generations = np.array([log.generation + int(row in reset) for row, log in enumerate(logs)])
        updates = {}
        for index, (name, field) in enumerate(fields.items()):
            phase = (rows + tick) % 5
            frames = tick // 2 + rows % 3 + ((phase == 2) & (index == 1))
            tags = generations - ((phase == 4) & (index == 0))
            updates[name] = event(field, frames, tags, phase != index, 10000 * tick + 1000 * index)
        expected = [log.step(row, updates, row in reset) for row, log in enumerate(logs)]
        np.testing.assert_array_equal(publisher.publish(updates, reset_ids=reset), expected, strict=True)
        values, valid = publisher.read()
        np.testing.assert_array_equal(publisher.generation, generations)
        np.testing.assert_array_equal(publisher.front, [len(log.history) % 2 for log in logs])
        np.testing.assert_array_equal(publisher.frame, [log.history[-1][0] if log.history else -1 for log in logs])
        for name, field in fields.items():
            slots = np.zeros((nenv, 2, field.shape[1]), dtype)
            bits = np.zeros((nenv, 2), bool)
            for row, log in enumerate(logs):
                for number, (_, snapshot) in enumerate(log.history, start=1):
                    bits[row, number % 2] = name in snapshot
                    slots[row, number % 2] = snapshot.get(name, 0)
            np.testing.assert_array_equal(publisher.buffers[name], slots, strict=True)
            np.testing.assert_array_equal(publisher.valid[name], bits, strict=True)
            np.testing.assert_array_equal(values[name], slots[rows, publisher.front], strict=True)
            np.testing.assert_array_equal(valid[name], bits[rows, publisher.front], strict=True)


@pytest.mark.parametrize('early,late', [('qpos', 'qvel'), ('qvel', 'qpos')])
def test_mixed_frames_hold_front(dtype, early, late):
    fields = templates(2, dtype)
    publisher = ViewSnapshotPublisher(fields, ('qpos', 'qvel'))
    initial = {name: event(field, 0, offset=10) for name, field in fields.items()}
    assert publisher.publish(initial).all()
    first = event(fields[early], 3, offset=30)
    second = event(fields[late], [2, 3], offset=20)
    np.testing.assert_array_equal(publisher.publish({early: first, late: second}), [False, True])
    np.testing.assert_array_equal(publisher.front, [1, 0])
    np.testing.assert_array_equal(publisher.frame, [0, 3])
    values, valid = publisher.read()
    for name in fields:
        np.testing.assert_array_equal(values[name][0], initial[name].value[0])
    np.testing.assert_array_equal(valid['time'], [True, False])
    first.value.fill(-1)
    assert not publisher.publish({early: event(fields[early], 2), late: event(fields[late], 3, complete=False)}).any()
    np.testing.assert_array_equal(publisher.publish({late: event(fields[late], 3)}), [True, False])
    np.testing.assert_array_equal(publisher.read()[0][early], event(fields[early], 3, offset=30).value)


@pytest.mark.parametrize('replay', [0, 4, 5])
def test_old_duplicate_and_late_optional(dtype, replay):
    fields = templates(1, dtype)
    publisher = ViewSnapshotPublisher(fields, ('qpos',))
    assert publisher.publish({'qpos': event(fields['qpos'], 5, offset=9)}).all()
    assert not publisher.publish({name: event(field, replay) for name, field in fields.items()}).any()
    assert not publisher.publish({}).any()
    values, valid = publisher.read()
    assert not valid['time'][0] and not valid['qvel'][0]
    values['qpos'].fill(0)
    valid['qpos'].fill(False)
    assert publisher.read()[0]['qpos'][0, 0] == 9
    assert publisher.read()[1]['qpos'][0]
    assert publisher.front[0] == 1


def test_reset_discards_pending_and_rejects_other_generations(dtype):
    fields = templates(3, dtype)
    publisher = ViewSnapshotPublisher(fields, ('qpos', 'qvel'))
    assert publisher.publish({name: event(field, 8) for name, field in fields.items()}).all()
    assert not publisher.publish({'qpos': event(fields['qpos'], 9)}).any()
    updates = {'qvel': event(fields['qvel'], 9, [1, 0, 1]), 'qpos': event(fields['qpos'], 10, [0, 1, 2])}
    np.testing.assert_array_equal(publisher.publish(updates, reset_ids=[2, 0]), [False, True, False])
    np.testing.assert_array_equal(publisher.frame, [-1, 9, -1])
    for name in fields:
        assert not publisher.valid[name][[0, 2]].any()
        assert not publisher.buffers[name][[0, 2]].any()
    updates = {name: event(field, 0, [2, 0, 2]) for name, field in fields.items()}
    np.testing.assert_array_equal(publisher.publish(updates, reset_ids=[0, 2]), [True, False, True])
    np.testing.assert_array_equal(publisher.frame, [0, 9, 0])


def test_optional_ahead_and_reused_slot(dtype):
    fields = templates(1, dtype)
    fields['qvel'] = np.empty((1, 0), dtype)
    publisher = ViewSnapshotPublisher(fields, ('qpos', 'qvel'))
    assert not publisher.publish({'time': event(fields['time'], 2, offset=42)}).any()
    for frame in range(1, 5):
        assert publisher.publish({name: event(fields[name], frame) for name in ('qpos', 'qvel')}).all()
        values, valid = publisher.read()
        assert valid['time'][0] == (frame == 2)
        assert values['time'][0, 0] == (42 if frame == 2 else 0)
        assert values['qvel'].shape == (1, 0)


def test_three_required_arrive_separately(dtype):
    fields = templates(2, dtype)
    publisher = ViewSnapshotPublisher(fields, tuple(fields))
    frame = 2**53 + 1
    assert not publisher.publish({'qvel': event(fields['qvel'], frame)}).any()
    assert not publisher.publish({'qpos': event(fields['qpos'], frame)}).any()
    assert not publisher.publish({'time': event(fields['time'], [frame - 1, frame], complete=[True, False])}).any()
    np.testing.assert_array_equal(publisher.frame, [-1, -1])
    assert publisher.publish({'time': event(fields['time'], frame)}).all()
    np.testing.assert_array_equal(publisher.frame, [frame, frame])


def test_invalid_batch_does_not_reset_or_stage(dtype):
    fields = templates(2, dtype)
    publisher = ViewSnapshotPublisher(fields, ('qpos', 'qvel'))
    with pytest.raises(ValueError):
        publisher.publish({'qpos': event(fields['qpos'], 1), 'qvel': event(fields['time'], 1)}, reset_ids=[0])
    assert not publisher.generation.any()
    assert not publisher.publish({'qvel': event(fields['qvel'], 1)}).any()
