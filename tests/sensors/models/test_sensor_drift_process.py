"""Closed-form moments and scalar replay of asynchronous sensor frames.

Replay the same drift program with changing intervals and availability.
"""

import math
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.models.sensor_drift_process.reference import sensor_drift_process
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_frame(dtype, count=1):
    shape = (count, 3)
    return dict(observation=np.full(shape, 10, dtype), drift=np.full(shape, 4, dtype),
                published=np.full(shape, -7, dtype), correlation_time=np.array([1, 2, 4], dtype),
                stationary_variance=np.array([4, 0, 0.25], dtype), elapsed=np.ones(shape, dtype),
                sample=np.ones(shape, dtype), due=np.ones(shape, bool), missing=np.zeros(shape, bool),
                frozen=np.zeros(shape, bool), reset=np.zeros(count, bool))


def check(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1))
    assert np.all(ratio <= 1), ratio.max()


def replay(inputs):
    for value in inputs.values():
        value.flags.writeable = False
    drift, published = sensor_drift_process(**inputs)
    expected = inputs['drift'].astype(np.float64)
    reading = inputs['published'].astype(np.float64)
    for row, channel in np.ndindex(expected.shape):
        index = row, channel
        if inputs['reset'][row]:
            expected[index] = reading[index] = 0
        duration = float(inputs['elapsed'][index])
        frozen = inputs['frozen'][index]
        if frozen or duration == 0:
            assert drift[index] == expected[index]
        else:
            retention = math.exp(-duration / float(inputs['correlation_time'][channel]))
            variance = float(inputs['stationary_variance'][channel]) * (1 - retention**2)
            expected[index] = retention * expected[index] + math.sqrt(variance) * float(inputs['sample'][index])
        observation = float(inputs['observation'][index])
        if not frozen and inputs['due'][index] and not inputs['missing'][index] and math.isfinite(observation):
            reading[index] = observation + expected[index]
        else:
            assert published[index] == reading[index]
    assert drift.dtype == published.dtype == inputs['observation'].dtype
    assert not np.shares_memory(drift, published)
    check(drift, expected)
    check(published, reading)
    return drift, published


def test_conditional_moments(dtype):
    inputs = reference_frame(dtype, 2)
    inputs['sample'][0] = -1
    inputs['elapsed'][:] = [0.25, 3, 8]
    inputs['stationary_variance'][1] = 9
    drift, _ = replay(inputs)
    retention = np.exp(-np.array([0.25, 1.5, 2.0]))
    check(drift.mean(axis=0), 4 * retention)
    check(drift.var(axis=0), [4, 9, 0.25] * (1 - retention**2))


def test_variable_intervals_without_noise(dtype):
    inputs = reference_frame(dtype, 3)
    inputs['stationary_variance'][:] = 0
    inputs['sample'][:] = np.nan
    inputs['elapsed'] = np.array([0, 0.5, 3], dtype)
    drift, _ = sensor_drift_process(**inputs)
    check(drift, 4 * np.exp(-np.array([[0], [0.5], [3]]) / [1, 2, 4]))
    assert_array_equal(drift[0], inputs['drift'][0], strict=True)
    inputs.update(drift=drift, elapsed=dtype(0.25))
    drift, _ = sensor_drift_process(**inputs)
    check(drift, 4 * np.exp(-np.array([[0.25], [0.75], [3.25]]) / [1, 2, 4]))


def test_short_and_long_limits(dtype):
    inputs = reference_frame(dtype)
    inputs['elapsed'][:] = [1e-18, 0, 1e5]
    inputs['drift'][0, 0] = 0
    inputs['stationary_variance'][0] = 1e18
    inputs['sample'][:] = [1, np.nan, -3]
    drift, published = sensor_drift_process(**inputs)
    tiny = float(inputs['elapsed'][0, 0])
    first = math.sqrt(-math.expm1(-2 * tiny) * float(inputs['stationary_variance'][0]))
    check(drift, [[first, 4, -1.5]])
    check(published, [[10 + first, 14, 8.5]])
    assert_array_equal(drift[0, 1:], [4, -1.5])


def test_outage_and_republication(dtype):
    inputs = reference_frame(dtype)
    inputs['due'][0, 0] = False
    inputs['missing'][0, 1] = True
    inputs['frozen'][0, 2] = True
    for duration in (0.125, 2, 0.75):
        inputs['elapsed'] = np.full((1, 3), duration, dtype)
        drift, published = replay(inputs)
        assert_array_equal(published, [[-7, -7, -7]])
        inputs.update(drift=drift, published=published)
    inputs.update(due=np.ones((1, 3), bool), missing=np.zeros((1, 3), bool),
                  frozen=np.zeros((1, 3), bool), elapsed=np.zeros((1, 3), dtype))
    _, published = replay(inputs)
    assert published[0, 2] == 14
    check(published[:, 1], [10 + 4 * math.exp(-2.875 / 2)])


def test_reset_before_freeze_and_sampling(dtype):
    inputs = reference_frame(dtype, 3)
    inputs['reset'][1] = True
    inputs['frozen'][:, 0] = True
    inputs['due'][:, 1] = False
    inputs['observation'][2, 2] = np.inf
    drift, published = replay(inputs)
    assert_array_equal(drift[:, 0], [4, 0, 4])
    assert_array_equal(published[:, :2], [[-7, -7], [0, 0], [-7, -7]])
    assert published[2, 2] == -7


def test_tail_permutation_and_isolation(dtype):
    rng = np.random.default_rng(581)
    inputs = reference_frame(dtype, 129)
    for key in ('observation', 'drift', 'published', 'sample'):
        inputs[key] = rng.normal(size=(129, 3)).astype(dtype)
    inputs['elapsed'] = rng.uniform(0.01, 5, (129, 3)).astype(dtype)
    for key in ('due', 'missing', 'frozen', 'reset'):
        inputs[key] = rng.random(inputs[key].shape) < 0.3
    inputs['reset'][-1] = True
    inputs['frozen'][-1] = False
    inputs['missing'][-1] = False
    inputs['due'][-1] = True
    drift, published = replay(inputs)
    order = np.roll(np.arange(129), 1)
    shuffled = {key: value[order] if len(value) == 129 else value for key, value in inputs.items()}
    shuffled['sample'][0, 0] += 1
    changed, reading = replay(shuffled)
    assert changed[0, 0] != drift[-1, 0]
    assert_array_equal(changed[1:], drift[:-1], strict=True)
    assert_array_equal(reading[1:], published[:-1], strict=True)


@pytest.mark.parametrize('field,bad', [
    ('elapsed', -1), ('elapsed', np.nan), ('elapsed', np.inf),
    ('correlation_time', 0), ('correlation_time', -1), ('correlation_time', np.inf),
    ('correlation_time', np.nan), ('stationary_variance', -1),
    ('stationary_variance', np.inf), ('stationary_variance', np.nan),
])
def test_invalid_even_when_frozen(dtype, field, bad):
    inputs = reference_frame(dtype)
    inputs['frozen'][:] = True
    inputs[field].flat[-1] = bad
    with pytest.raises(ValueError):
        sensor_drift_process(**inputs)


@pytest.mark.parametrize('field,bad', [
    ('elapsed', np.ones((2, 1))), ('reset', [0, 1]), ('due', [True] * 3),
    ('missing', np.zeros((2, 3))), ('drift', np.ones((2, 3), np.float32)),
    ('sample', np.zeros(3)), ('stationary_variance', 1), ('correlation_time', np.ones((2, 3))),
])
def test_invalid_layout(field, bad):
    inputs = reference_frame(np.float64, 2)
    inputs[field] = bad
    with pytest.raises(ValueError):
        sensor_drift_process(**inputs)


def kernel_frame(nenv):
    rng = np.random.default_rng(158 + nenv)
    shape = (nenv, 4)
    return dict(observation=rng.standard_normal(shape, np.float32), drift=rng.standard_normal(shape, np.float32),
                published=rng.standard_normal(shape, np.float32), correlation_time=np.array([1, 2, .25, 4], np.float32),
                stationary_variance=np.array([1, 0, 0.25, 2], np.float32), elapsed=0.5,
                sample=rng.standard_normal(shape, np.float32), due=np.ones(shape, bool), missing=np.zeros(shape, bool),
                frozen=np.zeros(shape, bool), reset=np.zeros(nenv, bool))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.sensor_drift_process import kernel as sensor
    from tests.support import kernel_contract_checks as _testing

    model = sensor.DriftSpec(4)
    kernel = sensor.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'nki':
        def simulate(data):
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, sensor.BINDING.segment)
            assert info['executed'] == 'simulator' and sensor.build(model) is kernel
            return result

        yield simulate
        return

    folder = tmp_path_factory.mktemp('sensor_drift')
    data = sensor.bind(**kernel_frame(7))
    initial, replay = compile_replay(kernel, data, folder)
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--lnc 1' in log and 'bir_sim finished' in log
    for actual, first in zip(replay(*next(kernel.batches(data))), initial, strict=True):
        np.testing.assert_array_equal(actual, first, strict=True)
    with patch.object(kernel, 'simulate_batch', new=replay):
        yield kernel.simulate


def compare(name, actual, reference):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(actual[~finite], reference[~finite])
    target = reference[finite].astype(np.float64)
    error = np.abs(actual[finite] - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
    assert np.all(ratio <= 1), (name, ratio.max())


def step(run, inputs, reference):
    from neuron_sim.sensors.models.sensor_drift_process import kernel as sensor

    expected = sensor_drift_process(**{**inputs, **reference})
    data = sensor.bind(**inputs)
    before = {name: getattr(data, name).copy() for name in sensor.BINDING.reads}
    result = run(data)
    for name, original in before.items():
        assert getattr(data, name).tobytes() == original.tobytes()
    advance = ~data.frozen & (data.elapsed > 0)
    publish = data.due & ~data.missing & ~data.frozen & np.isfinite(data.observation)
    for name, target, update in zip(sensor.BINDING.writes, expected, (advance, publish), strict=True):
        actual = getattr(result, name)
        held = np.where(data.reset, np.float32(0), before[name])
        assert actual[~update].tobytes() == held[~update].tobytes(), name
        compare(name, actual, target)
        inputs[name] = actual
        reference[name] = target


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_async_recovery(run, nenv):
    inputs = kernel_frame(nenv)
    reference = {}
    rows = np.arange(nenv)
    for index, duration in enumerate((0.125, 0.7, 2., 0., 0.0625)):
        inputs['elapsed'] = duration * (1 + rows / nenv)
        inputs['missing'][:, 0] = index in (1, 2)
        inputs['due'][:, 1] = index % 2 == 1
        inputs['frozen'][:, 2] = (rows + index) % 3 == 0
        inputs['reset'][:] = (rows % 5 == 2) & (index == 1)
        inputs['observation'] += np.float32(0.25)
        inputs['sample'] *= -1
        step(run, inputs, reference)


@pytest.mark.simulator
def test_short_long_and_zero(run):
    inputs = kernel_frame(1)
    inputs['elapsed'] = np.array([[1e-18, 0, 1e5, 0.5]], np.float32)
    inputs['stationary_variance'][0] = 1e18
    inputs['sample'][0] = [1, np.nan, -3, 1]
    inputs['drift'].fill(0)
    step(run, inputs, {})
    assert inputs['drift'][0, 0] > 1


@pytest.mark.simulator
def test_reset_then_freeze(run):
    inputs = kernel_frame(7)
    inputs['reset'][::2] = True
    inputs['frozen'][:, ::2] = True
    inputs['sample'][:, :3] = np.nan
    inputs['published'][1, 0] = -0.
    inputs['drift'][1, 2] = -0.
    step(run, inputs, {})


@pytest.mark.simulator
def test_nonfinite_observations(run):
    inputs = kernel_frame(7)
    inputs['observation'][0, :3] = [np.nan, np.inf, -np.inf]
    inputs['sample'][1, 2] = np.nan
    inputs['missing'][1, 2] = True
    reference = {}
    step(run, inputs, reference)
    inputs['observation'].fill(1)
    inputs['sample'].fill(0)
    inputs['missing'].fill(False)
    inputs['reset'][1] = True
    step(run, inputs, reference)


@pytest.mark.simulator
def test_runtime_coefficients(run):
    inputs = kernel_frame(129)
    reference = {}
    for scale in (0.5, 1., 2.):
        inputs['correlation_time'] *= scale
        inputs['stationary_variance'][:] = [scale, 1, 0, 0.5]
        inputs['sample'][:, 2] = np.nan
        inputs['elapsed'] = np.linspace(0, scale, 129 * 4, dtype=np.float32).reshape(129, 4)
        step(run, inputs, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('duration', [1e-8, 0.75, 16.])
def test_opposite_innovations(run, duration):
    inputs = kernel_frame(2)
    inputs['elapsed'] = duration
    inputs['drift'].fill(0)
    inputs['sample'][:] = [[-1], [1]]
    step(run, inputs, {})
    np.testing.assert_array_equal(inputs['drift'][0], -inputs['drift'][1])


@pytest.mark.simulator
def test_reset_at_zero_time(run):
    inputs = kernel_frame(7)
    inputs['elapsed'] = 0.
    inputs['sample'].fill(np.nan)
    inputs['reset'].fill(True)
    inputs['due'][:, 1] = False
    inputs['missing'][:, 2] = True
    inputs['frozen'][:, 3] = True
    step(run, inputs, {})
    np.testing.assert_array_equal(inputs['published'][:, 0], inputs['observation'][:, 0])


@pytest.mark.simulator
def test_tail_permutation(run):
    from neuron_sim.sensors.models.sensor_drift_process import kernel as sensor

    inputs = kernel_frame(129)
    inputs['missing'][-1, 0] = True
    inputs['frozen'][0, 2] = True
    inputs['reset'][1] = True
    inputs['elapsed'] = np.linspace(0., 3., 129, dtype=np.float32)
    reordered = {name: value[::-1] if value.shape[0] == 129 else value for name, value in inputs.items()}
    step(run, inputs, {})
    step(run, reordered, {})
    for name in sensor.BINDING.writes:
        assert inputs[name].tobytes() == reordered[name][::-1].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize(('name', 'bad'), [
    ('elapsed', -1), ('elapsed', np.inf), ('elapsed', np.nan), ('elapsed', np.zeros((7, 1))),
    ('correlation_time', [0, 1, 2, 3]), ('correlation_time', [1, 2, np.inf, 3]),
    ('stationary_variance', [1, -1, 0, 1]), ('stationary_variance', [1, 2, np.nan, 3]),
    ('drift', np.ones((7, 4))), ('published', np.ones((7, 3), np.float32)), ('sample', np.ones(4)),
    ('due', np.zeros((7, 4), np.int32)), ('missing', False), ('frozen', np.ones(7, bool)),
    ('reset', np.zeros((7, 1), bool)),
])
def test_nki_invalid_input(name, bad):
    from neuron_sim.sensors.models.sensor_drift_process import kernel as sensor

    inputs = kernel_frame(7)
    inputs[name] = bad
    with pytest.raises(ValueError):
        sensor.bind(**inputs)
