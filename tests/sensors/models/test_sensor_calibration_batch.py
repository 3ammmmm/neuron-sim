"""Independent scalar checks for grouped sensor calibration.

Compare complete calibration frames on both NKI execution paths.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.models.sensor_calibration_batch.reference import run
from neuron_sim.sensors.models.sensor_calibration_batch.reference import run as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def identity(dtype):
    return dict(matrix=np.stack([np.eye(3, dtype=dtype)] * 2), zero=np.zeros((2, 3), dtype),
                offset_slope=np.zeros((2, 3), dtype), gain=np.ones((2, 3), dtype),
                gain_slope=np.zeros((2, 3), dtype), reference=np.zeros(2, dtype))


def batch(dtype, count=3):
    rng = np.random.default_rng(670)
    raw = rng.uniform(-2, 2, (count, 4, 3)).astype(dtype)
    temperature = rng.uniform(15, 35, (count, 4)).astype(dtype)
    original = identity(dtype)
    original['matrix'] += rng.uniform(-0.4, 0.4, (2, 3, 3)).astype(dtype)
    original['reference'][:] = [20, 26]
    for name in ('zero', 'gain', 'offset_slope', 'gain_slope'):
        original[name] += rng.uniform(-0.05, 0.05, (2, 3)).astype(dtype)
    return raw, temperature, np.array([1, 0, 1, 1]), original


def expand(original, count):
    return {name: np.repeat(array[None], count, axis=0) for name, array in original.items()}


def reference_check(result, inputs, expected):
    raw, temperature, group, _ = inputs
    reading, valid, state = result
    assert state.keys() == expected.keys()
    for name, array in expected.items():
        np.testing.assert_array_equal(state[name], array, strict=True)
    np.testing.assert_array_equal(valid, np.ones(temperature.shape, bool), strict=True)
    reference = np.empty_like(raw)
    for env, sensor in np.ndindex(temperature.shape):
        slot = env, group[sensor]
        delta = temperature[env, sensor] - expected['reference'][slot]
        vector = []
        for axis in range(3):
            index = (*slot, axis)
            value = raw[env, sensor, axis] - expected['zero'][index]
            value -= delta * expected['offset_slope'][index]
            vector.append(value * (expected['gain'][index] + delta * expected['gain_slope'][index]))
        for axis, row in enumerate(expected['matrix'][slot]):
            reference[env, sensor, axis] = row[0]*vector[0] + row[1]*vector[1] + row[2]*vector[2]
    np.testing.assert_array_equal(reading, reference, strict=True)


@pytest.mark.parametrize('count', [0, 1, 129])
def test_identity(dtype, count):
    raw, temperature, group, _ = batch(dtype, count)
    reading, valid, state = run(raw, temperature, group, identity(dtype))
    np.testing.assert_array_equal(reading, raw, strict=True)
    assert valid.all() and state['matrix'].shape == (count, 2, 3, 3)


def test_matrix_columns(dtype):
    original = identity(dtype)
    original['matrix'][1] = [[2, -3, 5], [7, 11, -13], [-17, 19, 23]]
    reading, valid, _ = run(np.eye(3, dtype=dtype)[None], np.zeros((1, 3), dtype), [1, 1, 1], original)
    assert valid.all()
    np.testing.assert_array_equal(reading, [[[2, 7, -17], [-3, 11, 19], [5, -13, 23]]])


def test_temperature_sweep(dtype):
    original = identity(dtype)
    original['reference'][0] = 21
    original['zero'][0] = [1, 2, 3]
    original['offset_slope'][0] = [1, -1, 0]
    original['gain'][0] = [2, 3, 4]
    original['gain_slope'][0] = [0.5, 0, -1]
    raw = np.full((1, 3, 3), 5, dtype)
    reading, valid, _ = run(raw, np.array([[19, 21, 23]], dtype), [0, 0, 0], original)
    assert valid.all()
    np.testing.assert_array_equal(reading, [[[6, 3, 12], [8, 9, 8], [6, 15, 4]]])


def test_shared_group_switch_and_restore(dtype):
    inputs = batch(dtype, 129)
    raw, temperature, group, original = inputs
    baseline = expand(original, 129)
    replacement = expand(original, 129)
    for array in replacement.values():
        array += np.linspace(0.01, 0.2, array.size, dtype=dtype).reshape(array.shape)
    for array in (raw, temperature, group, *original.values(), *replacement.values()):
        array.flags.writeable = False
    selected = np.zeros((129, 2), bool)
    selected[0, 0] = selected[128, 1] = True
    selected[37] = True
    expected = expand(original, 129)
    for name in expected:
        for slot in ((0, 0), (37, 0), (37, 1), (128, 1)):
            expected[name][slot] = replacement[name][slot]
    first = run(*inputs, recalibrate=selected, replacement=replacement)
    reference_check(first, inputs, expected)
    for array in first[2].values():
        array.flags.writeable = False
    changed = raw, temperature + dtype(3), group, original
    held = run(*changed, state=first[2])
    reference_check(held, changed, expected)
    reset = np.zeros_like(selected)
    reset[37, 1] = reset[128, 1] = True
    update = np.arange(129) == 128
    for name in expected:
        expected[name][37, 1] = baseline[name][37, 1]
        expected[name][128, 1] = baseline[name][128, 1]
        expected[name][128, 0] = replacement[name][128, 0]
    final = run(*inputs, state=held[2], replacement=replacement, recalibrate=update, restore=reset)
    reference_check(final, inputs, expected)
    reference_check(run(*inputs, state=final[2], restore=np.ones(129, bool)), inputs, baseline)


@pytest.mark.parametrize('fault', ['raw', 'temperature', 'valid', 'overflow', 'matrix'])
def test_fault_isolation(dtype, fault):
    raw, temperature, group, _ = batch(dtype)
    original = identity(dtype)
    state = expand(original, 3)
    mask = np.ones((3, 4), bool)
    good = mask.copy()
    good[1, 2] = False
    if fault == 'raw':
        raw[1, 2, 0] = np.nan
    elif fault == 'temperature':
        temperature[1, 2] = -np.inf
    elif fault == 'valid':
        mask[1, 2] = False
    elif fault == 'overflow':
        raw[1, 2, 1] = np.finfo(dtype).max
        state['gain'][1, 1, 1] = 2
    else:
        state['matrix'][1, 1, 0, 2] = np.inf
        good[1, [0, 3]] = False
    expected = raw.copy()
    expected[~good] = 0
    if fault == 'overflow':
        expected[1, [0, 3], 1] *= 2
    with np.errstate(all='raise'):
        reading, valid, current = run(raw, temperature, group, original, state=state, valid=mask)
    np.testing.assert_array_equal(valid, good, strict=True)
    np.testing.assert_array_equal(reading, expected, strict=True)
    for name in state:
        np.testing.assert_array_equal(current[name], state[name], strict=True)
        assert not np.shares_memory(current[name], state[name])


@pytest.mark.parametrize('group', [[-1, 0, 1, 1], [0, 2, 0, 0], [0.5]*4, [0, 1]])
def test_invalid_group(group):
    raw, temperature, _, original = batch(np.float32)
    with pytest.raises(ValueError, match='group'):
        run(raw, temperature, group, original)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv

    simulate = _conv.Kernel.simulate_batch
    calls = []
    if request.param == 'trn2':
        compiler = compiled.fresh()

    def execute(kernel, *args):
        calls.append(kernel.segment)
        assert kernel.segment == 'sensor_calibration_batch'
        assert kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            outputs = simulate(kernel, *args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
        assert np.isin(outputs[1], [0., 1.]).all()
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', execute)
    yield calls
    assert calls


def parameters(rng, prefix):
    def sample(*tail):
        return rng.uniform(-.12, .12, (*prefix, *tail)).astype('f')

    return dict(matrix=np.eye(3, dtype='f') + sample(3, 3), zero=sample(3), offset_slope=sample(3),
                gain=1 + sample(3), gain_slope=sample(3), reference=20 + sample() * 10)


def kernel_check(actual, expected):
    reading, good, state = actual
    target, valid, history = expected
    np.testing.assert_array_equal(good, valid, strict=True)
    assert state.keys() == history.keys()
    for name in history:
        np.testing.assert_array_equal(state[name], history[name], strict=True)
    assert reading.dtype == np.float32 and reading.shape == target.shape
    np.testing.assert_array_equal(reading[~valid], target[~valid])
    error = np.abs(reading.astype('d') - target)
    ratio = error / ((np.abs(target.astype('d')) + 1) * (16 * np.finfo('f').eps))
    assert ratio.max(initial=0) <= 1


@pytest.mark.simulator
def test_state_without_sensors(launch):
    from neuron_sim.sensors.models.sensor_calibration_batch import kernel as device

    rng = np.random.default_rng(991)
    inputs = np.empty((2, 0, 3), 'f'), np.empty((2, 0), 'f'), np.empty(0, 'i'), parameters(rng, (1,))
    options = dict(replacement=parameters(rng, (2, 1)), recalibrate=np.array([True, False]))
    kernel_check(device.run(*inputs, **options), reference(*inputs, **options))
    assert len(launch) == 1


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [
    ('identity', 1), ('cross_axis', 3), ('drift', 17), ('fault', 129), ('overflow', 5),
    ('switch', 129), ('per_group', 129), ('restore', 7), ('bad_state', 13), ('whole_env', 11),
])
def test_calibration(launch, case, nenv):
    from neuron_sim.sensors.models.sensor_calibration_batch import kernel as device

    rng = np.random.default_rng(167 + nenv)
    group = np.array([2, 0, 2, 1])
    raw = rng.normal(size=(nenv, 4, 3)).astype('f')
    temperature = rng.uniform(10, 32, (nenv, 4)).astype('f')
    original = parameters(rng, (3,))
    options = {}
    frames = 1
    if case == 'identity':
        original['matrix'][:] = np.eye(3)
        original['gain'].fill(1)
        for name in ('zero', 'gain_slope', 'offset_slope'):
            original[name].fill(0)
    elif case == 'cross_axis':
        original['matrix'][2] = [[1, 2, 3], [4, -5, 6], [-7, 8, 9]]
        raw[:, 0] = np.eye(3)
    elif case == 'drift':
        temperature[:] = original['reference'][group] + np.linspace(-20, 20, nenv)[:, None]
    elif case == 'fault':
        options['valid'] = np.ones_like(temperature, bool)
        options['valid'][0, 1] = False
        raw[128, 2, 1] = np.nan
        temperature[9, 3] = -np.inf
        frames = 2
    elif case == 'overflow':
        raw[1, 0, 2] = np.finfo('f').max
        original['gain'][2, 2] = 10
    elif case == 'switch':
        frames = 3
    else:
        update = np.zeros((nenv, 3), bool)
        update[[0, -1], [1, 2]] = True
        replacement = parameters(rng, update.shape)
        options.update(recalibrate=update, replacement=replacement)
        if case == 'restore':
            options['state'] = parameters(rng, update.shape)
            options['restore'] = np.arange(nenv) == 0
        elif case == 'bad_state':
            replacement['matrix'][-1, 2, 0, 1] = np.nan
            replacement['gain'][1, 0, 1] = np.inf
        elif case == 'whole_env':
            options['recalibrate'] = np.arange(nenv) % 2 == 0
        frames = 3

    width = 2 if case == 'switch' else 1
    actual_state = expected_state = options.pop('state', None)
    for frame in range(frames):
        if frame:
            raw = rng.normal(size=raw.shape).astype('f')
            options = {}
            if case == 'switch':
                group = (group + 1) % 3
            elif frame == 2:
                reset = np.zeros((nenv, 3), bool)
                reset[-1, 2] = True
                options['restore'] = reset
        inputs = raw, temperature, group, original
        expected = reference(*inputs, state=expected_state, **options)
        with np.errstate(over='ignore', invalid='ignore'):
            actual = device.run(*inputs, state=actual_state, **options, G=width)
        kernel_check(actual, expected)
        actual_state, expected_state = actual[2], expected[2]
    assert len(launch) == frames * ((nenv + 128 * width - 1) // (128 * width))
