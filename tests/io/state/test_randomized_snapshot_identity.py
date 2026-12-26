"""Join model draw addresses to independently published slider states."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.io.randomization.randomize_step import reference as randomizer
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support.cases.randomization_step_reference import initial_history, randomization_step, slider_model
from tests.io.randomization.test_randomize_step import _word

WIDTH = 14
PERIOD = 2**64
equal = np.testing.assert_array_equal


def _source(size):
    rows = np.arange(size, dtype=np.uint32)
    counts = rows.astype(np.uint64) * (2**32 + 5) + 3
    counts[-1] = PERIOD - 4
    return dict(seed=7919, channel=23, env_ids=7001 + 37 * np.roll(rows[::-1], 1),
                episodes=rows % 5, counts=counts)


def _spec(dtype):
    material = dict(group=np.empty(0, int), geom_friction=np.empty((0, 3), dtype),
                    geom_solref=np.empty((0, 2), dtype), geom_solimp=np.empty((0, 5), dtype))
    inertia = dict(body_mass=np.array([1, 2], dtype), body_ipos=np.zeros((2, 3), dtype),
                   body_inertia=np.tile(np.eye(3, dtype=dtype), (2, 1, 1)), reference=np.zeros((2, 3), dtype))
    ranges = dict(material_offset=np.empty((0, 10, 2), dtype), mass_scale=np.array([[1, 2], [1, 2]], dtype),
                  shape_scale=np.ones((2, 3, 2), dtype), com_offset=np.zeros((2, 3, 2), dtype))
    return dict(material=material, inertia=inertia, ranges=ranges)


def _expected(source, draws, installed, dtype):
    size = len(draws)
    words = np.zeros((size, WIDTH), np.uint32)
    scale = np.ones((size, 2), dtype)
    start = np.zeros(size, np.uint64)
    version = np.zeros_like(start)
    counts = source['counts'].copy()
    bits = 24 if dtype == np.float32 else 32

    def factors(pair):
        return 1 + (pair >> (32 - bits)).astype(float) / 2**bits

    for row in np.flatnonzero(draws):
        offset = WIDTH * (int(draws[row]) - 1)
        start[row] = (int(counts[row]) + offset) % PERIOD
        counts[row] = (int(start[row]) + WIDTH) % PERIOD
        words[row] = [_word(source, row, offset + column) for column in range(WIDTH)]
        if installed[row]:
            offset = WIDTH * (int(installed[row]) - 1)
            version[row] = (int(source['counts'][row]) + offset) % PERIOD
            scale[row] = factors(np.array([_word(source, row, offset + axis) for axis in range(2)], np.uint32))
    sampled = factors(words[:, :2]).astype(dtype)
    sampled[draws == 0] = 0
    return dict(env_ids=source['env_ids'], episodes=source['episodes'], counts=counts, model_version=version,
                history_start=start, history_valid=draws > 0, words=words, mass_scale=sampled,
                model_valid=installed > 0, body_mass=scale * np.array([1, 2], dtype),
                body_ipos=np.zeros((size, 2, 3), dtype), body_inertia=scale[..., None, None] * np.eye(3))


def _bounded(actual, target, dtype, name):
    assert actual.dtype == dtype and actual.shape == target.shape
    ratio = abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + abs(target)))
    worst = ratio.max(initial=0.)
    assert worst <= 1, (name, worst)
    return worst


def _advance(record, data, size, dtype):
    history = initial_history(record['env_ids'], record['episodes'], record['counts'], dtype)
    for name in ('body_mass', 'body_ipos', 'body_inertia'):
        history[name] = record[name]
    for name in ('qpos', 'qvel'):
        history[name] = getattr(data, name)[:size].copy()
    result = randomization_step(history, np.zeros(size, bool))
    for name in ('body_mass', 'body_ipos', 'body_inertia', 'counts'):
        equal(result[name], record[name], strict=True, err_msg=name)
    data.qpos[:size], data.qvel[:size] = result['qpos'], result['qvel']
    data.time[:size] += 1 / 32


def _replay(size, dtype, interleaved):
    source = _source(size)
    spec = _spec(dtype)
    model = loader.put_model(slider_model()).cast(dtype)
    data = loader.make_data(model, 128 * ((size + 127) // 128), dtype)
    rows = np.arange(size)
    position = np.column_stack((rows + 1, -rows - 2)) / 256
    velocity = np.column_stack((rows % 7, rows % 3 - 1)) / 16
    data.qpos[:size], data.qvel[:size] = position, velocity
    generation = source['episodes'].astype(np.int64)
    frame = np.zeros(size, np.int64)
    draws = np.zeros_like(frame)
    installed = np.zeros_like(frame)
    version = np.zeros(size, np.uint64)
    valid = np.zeros(size, bool)
    empty = np.zeros(size, bool)
    first = np.isin(rows, [0, size - 1, size - 2])
    second = np.isin(rows, [1, size // 2, size - 1])
    events = [('initial', empty, empty), ('first', first, first), ('empty', empty, empty)]
    if interleaved:
        events.extend([('write', empty, empty), ('second', second, second), ('draw', first, empty)])
    events.append(('step', empty, empty))
    record = snapshot = None
    retained = []
    maximum = 0.
    for tick, (event, selected, apply) in enumerate(events):
        draws[selected] += 1
        installed[apply] = draws[apply]
        expected = _expected(source, draws, installed, dtype)
        committed = np.full(size, event in ('initial', 'step'))
        if event == 'write':
            committed = second
            data.qvel[rows[second]] = velocity[second] + .25
            velocity[second] += .25
        elif event == 'step':
            _advance(record, data, size, dtype)
            velocity += np.array([8, -6]) / expected['body_mass'].astype(float) / 32
            position += velocity / 32
        else:
            stream = dict(source, counts=source['counts'] if record is None else record['counts'])
            record = randomizer.randomize_step(**spec, **stream, selected=selected, apply=apply, current=record)
            equal(record['applied'], apply, strict=True)
            equal(record['bad'], empty, strict=True)
            version = np.where(record['applied'], record['history_start'], version)
            valid = valid | record['applied']
        frame[committed] = tick
        snapshot = batch_view_step(model, data, nenv=size, generation=generation, frame=frame,
                                   ready=~empty, previous=snapshot)
        actual = dict(record, model_version=version, model_valid=valid)
        for name, target in expected.items():
            if name == 'body_inertia':
                maximum = max(maximum, _bounded(actual[name], target, dtype, name))
            else:
                equal(actual[name], target, strict=True, err_msg=f'{event}: {name}')
        equal(model.body_mass, np.array([0, 1, 2], dtype), strict=True)
        published = dict(frame=snapshot.frame, generation=snapshot.generation, ready=snapshot.ready,
                         committed=snapshot.committed, qpos=snapshot.data.qpos, qvel=snapshot.data.qvel,
                         time=snapshot.data.time)
        assert not any(value.flags.writeable for value in published.values())
        retained.append((published, {name: value.copy() for name, value in published.items()}))
        repeated = np.array([size - 1, 0, max(0, size - 2), size - 1])
        edited = snapshot.read(env_ids=repeated)
        edited['qpos'][0] = -99
        assert not np.any(edited['qpos'][-1] == -99)
        for request in (rows, repeated, rows[:0], repeated):
            view = snapshot.read(env_ids=request, joint_ids=[1, 0])
            equal(view['env_ids'], request, strict=True)
            for name in ('env_ids', 'model_version', 'counts', 'body_mass'):
                equal(actual[name][view['env_ids']], expected[name][request], strict=True, err_msg=name)
            for name, target in dict(frame=frame, generation=generation, ready=~empty, committed=committed).items():
                equal(view[name], target[request], strict=True, err_msg=name)
            equal(view['time'], np.full(len(request), int(event == 'step') / 32, dtype), strict=True)
            for name, values in (('qpos', position), ('qvel', velocity)):
                target = values[request, ::-1, None] if request.size else np.empty((0, 2, 0))
                if event == 'step':
                    maximum = max(maximum, _bounded(view[name], target, dtype, name))
                    if len(request):
                        testing.assert_fields(view, {name: target}, 'step_smooth', dtype=dtype)
                else:
                    equal(view[name], target.astype(dtype), strict=True, err_msg=name)
            retained.append((view, {name: value.copy() for name, value in view.items()}))
        retained.append((record, {name: value.copy() for name, value in record.items()}))
        for original, saved in retained:
            for name, value in saved.items():
                equal(original[name], value, strict=True, err_msg=f'retained {name}')


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('interleaved', [False, True])
def test_snapshot_identity(size, dtype, interleaved):
    _replay(size, dtype, interleaved)


@pytest.mark.parametrize('fault,field', [('stale', 'model_version'), ('shared', 'words'),
                                         ('overwrite', 'retained body_mass')])
def test_reject_snapshot_corruption(monkeypatch, fault, field):
    original = randomizer.randomize_step
    stream = randomizer.env_random_stream

    def shared_stream(*args, **kwargs):
        words, unit, counts = stream(*args, **kwargs)
        words[-1], unit[-1] = words[0], unit[0]
        return words, unit, counts

    def corrupt(**options):
        result = original(**options)
        if options['apply'].any():
            if fault == 'stale':
                result['history_start'] = options['current']['history_start']
            else:
                options['current']['body_mass'][:] = result['body_mass']
        return result

    if fault == 'shared':
        monkeypatch.setattr(randomizer, 'env_random_stream', shared_stream)
    else:
        monkeypatch.setattr(randomizer, 'randomize_step', corrupt)
    with pytest.raises(AssertionError, match=field):
        _replay(7, np.float32, True)
