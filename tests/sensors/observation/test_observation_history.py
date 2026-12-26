"""Compare every returned field, feeding device state back across frames."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_history.reference import observation_history
from neuron_sim.sensors.observation.observation_history.reference import observation_history as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def check_sequence(run, nenv, capacity, width, steps, empty=False):
    rng = np.random.default_rng(117)
    env = np.arange(nenv)
    ring = rng.standard_normal((nenv, capacity, width), dtype=np.float32)
    cursor = (env + capacity - 1) % capacity
    length = capacity - env % (capacity + 1)
    actual = ring, cursor, length
    expected = tuple(field.copy() for field in actual)
    for step in range(steps):
        obs = rng.standard_normal((nenv, width), dtype=np.float32)
        if width:
            obs[0, 0] = [-0., np.inf, -np.inf, np.nan][step % 4]
        active = (env + step) % 4 != 1
        active[0] = True
        ids = env[(env + step) % 7 == 1] if step % 3 == 0 else env[:0]
        if nenv > 1 and step == 1:
            ids = np.array([nenv - 1, 1, nenv - 1])
            active[-1] = False
        ages = [] if empty else np.roll([capacity - 1, 0, 1, capacity, 0, 2**40], step)
        options = dict(active=active, reset_ids=ids, fill_value=-9.25 - step)
        expected = reference(obs, *expected[:3], ages, **options)
        inputs = (obs, *actual[:3], active, ids)
        saved = tuple(field.copy() for field in inputs)
        actual = run(obs, *actual[:3], ages, **options)
        for before, after in zip(saved, inputs, strict=True):
            np.testing.assert_array_equal(after, before, strict=True)
        for field in expected._fields:
            got, want = getattr(actual, field), getattr(expected, field)
            if want.dtype == np.float32:
                got, want = got.view(np.uint32), want.view(np.uint32)
            np.testing.assert_array_equal(got, want, strict=True, err_msg=f'{field} frame {step}')


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,width', [(1, 1), (7, 3), (129, 8), (5, 0)])
@pytest.mark.parametrize('capacity', [1, 2, 5])
def test_sequence(nenv, width, capacity):
    from neuron_sim.sensors.observation.observation_history import kernel as history
    check_sequence(history.observation_history, nenv, capacity, width, 3 * capacity + 2)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_empty_read(nenv):
    from neuron_sim.sensors.observation.observation_history import kernel as history
    check_sequence(history.observation_history, nenv, 3, 4, 5, empty=True)


@pytest.mark.simulator
def test_default_active_and_grouped_batches(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.observation_history import kernel as history
    obs = np.arange(257 * 3, dtype=np.float32).reshape(257, 3)
    ring = np.full((257, 3, 3), np.nan, np.float32)
    args = obs, ring, np.arange(257, dtype=np.uint16) % 3, np.full(257, 3), [0, 2, 1]
    spec, data = history.bind(*args, reset_ids=[0, 256])
    kernel = history.build(spec, G=2)
    launches = []
    simulate = _conv.nki.simulate

    def track(function):
        launches.append(function)
        return simulate(function)

    monkeypatch.setattr(_conv.nki, 'simulate', track)
    actual = history.unpack(spec, kernel.simulate(data))
    assert launches == [kernel.function, kernel.function]
    for got, want in zip(actual, reference(*args, reset_ids=[0, 256]), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('name,value', [('cursor', [-1]), ('cursor', [3]), ('length', [4]), ('ages', [-1]),
                                        ('active', [1]), ('reset_ids', [1])])
def test_invalid(name, value):
    from neuron_sim.sensors.observation.observation_history import kernel as history
    args = dict(obs=np.zeros((1, 2), np.float32), ring=np.zeros((1, 3, 2), np.float32),
                cursor=np.zeros(1, int), length=np.zeros(1, int), ages=[0])
    args[name] = np.asarray(value)
    with pytest.raises(IndexError if name == 'reset_ids' else ValueError, match=name):
        history.observation_history(**args)


@pytest.mark.simulator
def test_capacity_guard():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.observation_history import kernel as history
    with pytest.raises(_conv.CapacityError):
        history.build(history.HistorySpec(16, 4096, 1))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config
    from neuron_sim.sensors.observation.observation_history import kernel as history
    compiler = compiled_support.namespace()

    def run(*args, **kwargs):
        spec, data = history.bind(*args, **kwargs)
        kernel = history.build(spec)
        batches = []
        for inputs in kernel.batches(data):
            folder = tmp_path_factory.mktemp('history')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert stats['instructions']['Vector'] > 0
            assert 0 < stats['instructions']['DMA'] <= kernel.instructions['DMA']
            assert 0 < stats['sbuf_bytes_per_partition'] <= history._conv.CAPACITY
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        fields = {}
        for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            host = getattr(data, name)
            values = np.concatenate(chunks)[:data.nenv].reshape(host.shape)
            assert values.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
            if name == 'valid':
                assert np.isin(values, [0, 1]).all()
            fields[name] = values.astype(host.dtype, copy=False)
        return history.unpack(spec, data.replace(**fields))

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,width', [(1, 1), (7, 3), (129, 4), (5, 0)])
@pytest.mark.parametrize('capacity,empty', [(1, False), (2, False), (3, False), (2, True)])
def test_compiled_history(compiled, nenv, width, capacity, empty):
    check_sequence(compiled, nenv, capacity, width, 4, empty)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("nenv,width", [(1, 1), (7, 3), (129, 8), (5, 0)])
@pytest.mark.parametrize("capacity", [1, 2, 5])
def test_chronological_lists(dtype, nenv, width, capacity):
    rng = np.random.default_rng(17)
    ring = np.zeros((nenv, capacity, width), dtype=dtype)
    cursor = np.zeros(nenv, dtype=np.intp)
    length = np.zeros_like(cursor)
    past = [[] for _ in range(nenv)]
    envs = np.arange(nenv)
    ages = [capacity - 1, 0, capacity, *range(capacity), capacity + 7]
    for step in range(6 * capacity + 7):
        obs = rng.normal(size=(nenv, width)).astype(dtype)
        active = (envs + step) % 4 != 1
        reset_ids = envs[(envs != 0) & ((step + envs) % (2 * capacity + 3) == 0)][::-1]
        for env in reset_ids:
            past[env].clear()
        expected_ring = np.zeros_like(ring)
        expected_cursor = np.zeros_like(cursor)
        expected_length = np.zeros_like(length)
        indices = np.full((nenv, len(ages)), -1, dtype=np.intp)
        view = np.full((*indices.shape, width), -9.5, dtype=dtype)
        for env, frames in enumerate(past):
            if active[env]:
                frames.append(obs[env].copy())
            slots = []
            slot = 0
            for frame in frames:
                expected_ring[env, slot] = frame
                slots.append(slot)
                slot += 1
                if slot == capacity:
                    slot = 0
            expected_cursor[env] = slot
            expected_length[env] = min(len(frames), capacity)
            for column, age in enumerate(ages):
                if age < capacity and age < len(frames):
                    indices[env, column] = slots[-1 - age]
                    view[env, column] = frames[-1 - age]

        result = observation_history(obs, ring, cursor, length, ages, active=active,
                                     reset_ids=reset_ids, fill_value=-9.5)
        ring, cursor, length = result.ring, result.cursor, result.length
        assert_array_equal(ring, expected_ring, strict=True)
        assert_array_equal(cursor, expected_cursor, strict=True)
        assert_array_equal(length, expected_length, strict=True)
        assert_array_equal(result.indices, indices, strict=True)
        assert_array_equal(result.view, view, strict=True)
        assert_array_equal(result.valid, indices != -1, strict=True)


def test_reset_before_write_even_when_paused(dtype):
    ring = np.arange(1, 13, dtype=dtype).reshape(4, 3, 1)
    obs = np.array([[21], [22], [23], [24]], dtype=dtype)
    cursor = np.array([2, 1, 0, 1], dtype=np.uint8)
    length = np.array([3, 3, 3, 1], dtype=np.int32)
    inputs = (obs, ring, cursor, length)
    originals = [value.copy() for value in inputs]
    result = observation_history(*inputs, [0, 2, 1], active=[True, False, True, False], reset_ids=[1, 0, 1])
    for value, original in zip(inputs, originals, strict=True):
        assert_array_equal(value, original, strict=True)
    assert_array_equal(result.ring[..., 0], [[21, 0, 0], [0, 0, 0], [23, 8, 9], [10, 11, 12]])
    assert_array_equal(result.cursor, [1, 0, 1, 1])
    assert_array_equal(result.length, [1, 0, 3, 1])
    assert_array_equal(result.indices, [[0, -1, -1], [-1, -1, -1], [0, 1, 2], [0, -1, -1]])
    assert_array_equal(result.view[..., 0], [[21, 0, 0], [0, 0, 0], [23, 8, 9], [10, 0, 0]])
    assert_array_equal(result.valid, [[True, False, False], [False] * 3, [True] * 3, [True, False, False]])


def test_empty_request_still_writes(dtype):
    obs = np.array([[np.nan, np.inf, -np.inf]], dtype=dtype)
    state = np.zeros(1, dtype=np.int32)
    result = observation_history(obs, np.zeros((1, 2, 3), dtype=dtype), state, state, [])
    assert_array_equal(result.ring[:, 0], obs, strict=True)
    assert_array_equal(result.cursor, [1])
    assert_array_equal(result.length, [1])
    assert result.indices.shape == result.valid.shape == (1, 0)
    assert result.view.shape == (1, 0, 3)


@pytest.mark.parametrize("field,value", [
    ("obs", np.zeros((2, 1), dtype=int)), ("ring", np.zeros((2, 0, 1))),
    ("ring", np.zeros((2, 3, 2))), ("ring", np.zeros((2, 3, 1), dtype=np.float32)),
    ("cursor", np.array([-1, 0])), ("cursor", np.array([0, 3])), ("cursor", np.zeros(2)),
    ("length", np.array([4, 0])), ("length", np.array([0, -1])), ("length", np.array([1])),
    ("ages", [-1]), ("ages", [0.5]), ("ages", [[0]]), ("active", [1, 0]), ("active", [True]),
    ("reset_ids", [True]), ("reset_ids", [-1]), ("reset_ids", [2]),
])
def test_invalid_input(field, value):
    args = dict(obs=np.ones((2, 1)), ring=np.zeros((2, 3, 1)), cursor=np.zeros(2, dtype=int),
                length=np.zeros(2, dtype=int), ages=[0])
    args[field] = value
    error = IndexError if field == "reset_ids" and value != [True] else ValueError
    with pytest.raises(error, match=field):
        observation_history(**args)
