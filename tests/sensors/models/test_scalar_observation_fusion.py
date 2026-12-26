"""Check scalar observation fusion against NKI and replay the same scheduled trn2 graph across frames."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.models.scalar_observation_fusion.reference import FusionState, scalar_observation_fusion
from neuron_sim.sensors.models.scalar_observation_fusion.reference import scalar_observation_fusion as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    ratio = abs(actual.astype(np.float64) - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('reverse', [False, True])
def test_two_sources(dtype, reverse):
    order = [1, 0] if reverse else [0, 1]
    readings = np.array([[[11, -5]]], dtype)
    noise = np.array([2, 8], dtype)
    bias = np.array([1, -1], dtype)
    result = scalar_observation_fusion(readings[..., order], 9, 7, bias[order], noise[order])
    _check(result.state.estimate, [[(8 * 10 - 2 * 4) / 10]], dtype)
    _check(result.state.variance, [[2 * 8 / 10]], dtype)
    _check(result.weights[..., order], [[[0.8, 0.2]]], dtype)
    _check(result.contribution[..., order], [[[8, -0.8]]], dtype)
    np.testing.assert_array_equal(result.count, [[2]])
    np.testing.assert_array_equal(result.state.initialized, [[True]])


def test_prior_once(dtype):
    state = FusionState(np.array([[10]], dtype), np.array([[1]], dtype), np.array([[True]]))
    result = scalar_observation_fusion(np.array([[[2, 14]]], dtype), 0.5, 2, 0, [1, 2], state=state)
    _check(result.state.estimate, [[7]], dtype)
    _check(result.state.variance, [[0.5]], dtype)
    _check(result.weights, [[[0.5, 0.25]]], dtype)
    _check(result.contribution, [[[1, 3.5]]], dtype)


def test_missing_then_recovery(dtype):
    missing = np.array([[[np.nan, np.inf, -np.inf]]], dtype)
    empty = scalar_observation_fusion(missing, 1, 5, 0, 1)
    assert not empty.state.initialized.any()
    assert not empty.state.estimate.any() and not empty.state.variance.any()
    frame = np.array([[[8, 500, np.nan]]], dtype)
    valid = np.array([[[True, False, True]]])
    first = scalar_observation_fusion(frame, 1, 5, 2, 3, valid=valid, state=empty.state)
    assert first.state.initialized.all() and first.count.item() == 1
    state = first.state
    for elapsed, expected in [(0, 3), (2, 7), (0.5, 8)]:
        result = scalar_observation_fusion(missing, elapsed, 2, 0, 1, state=state)
        state = result.state
        assert state.initialized.all() and state.estimate.item() == 6 and state.variance.item() == expected
        assert not result.count.any() and not result.weights.any() and not result.contribution.any()
    recovered = scalar_observation_fusion(frame, 1, 2, -4, 2, valid=valid, state=state)
    _check(recovered.state.estimate, [[11]], dtype)
    _check(recovered.state.variance, [[10 / 6]], dtype)
    _check(recovered.weights, [[[5 / 6, 0, 0]]], dtype)


def test_reset_before_freeze(dtype):
    initial = FusionState(np.arange(1, 5, dtype=dtype)[:, None], np.ones((4, 1), dtype), np.ones((4, 1), bool))
    for field in initial:
        field.flags.writeable = False
    result = scalar_observation_fusion(np.full((4, 1, 1), 9, dtype), 1, 2, 1, 3, state=initial,
                                       reset=[False, True, True, False], active=[False, False, True, True])
    np.testing.assert_array_equal(result.state.estimate[:, 0], [1, 0, 8, 6])
    np.testing.assert_array_equal(result.state.variance[:, 0], [1, 0, 3, 1.5])
    np.testing.assert_array_equal(result.state.initialized[:, 0], [True, False, True, True])
    np.testing.assert_array_equal(result.count[:, 0], [0, 0, 1, 1])
    np.testing.assert_array_equal(result.weights[:, 0, 0], [0, 0, 1, 0.5])
    np.testing.assert_array_equal(result.contribution[:, 0, 0], [0, 0, 8, 4])


def test_exact_prior_and_zero_sources(dtype):
    state = FusionState(np.array([[4]], dtype), np.zeros((1, 1), dtype), np.array([[True]]))
    exact = scalar_observation_fusion(np.ones((1, 1, 2), dtype), 0, 3, 0, 1, state=state)
    assert exact.count.item() == 2 and not exact.weights.any() and not exact.contribution.any()
    assert exact.state.estimate.item() == 4 and exact.state.variance.item() == 0
    predicted = scalar_observation_fusion(np.empty((1, 1, 0), dtype), 2, 3, 0, 1, state=exact.state)
    assert predicted.state.variance.item() == 6 and predicted.count.item() == 0


@pytest.mark.parametrize('nenv', [1, 129])
def test_information_form(dtype, nenv):
    rng = np.random.default_rng(55)
    shape = (nenv, 3)
    full = (*shape, 5)
    dt = rng.uniform(0, 3, shape).astype(dtype)
    rate = np.array([0, 0.25, 2], dtype)
    bias = rng.normal(size=full[1:]).astype(dtype)
    noise = np.exp(rng.uniform(-6, 6, full)).astype(dtype)
    state = None
    for step in range(4):
        obs = rng.normal(size=full).astype(dtype)
        valid = rng.random(full) > 0.3
        obs[..., step] = np.nan
        active = np.arange(nenv) % 7 != step + 1
        reset = np.arange(nenv) % 11 == step
        result = scalar_observation_fusion(obs, dt, rate, bias, noise, valid=valid, state=state,
                                           active=active, reset=reset)
        mean = np.zeros(shape)
        variance = np.zeros(shape)
        initialized = np.zeros(shape, bool)
        count = np.zeros(shape, int)
        weights = np.zeros(full)
        contribution = np.zeros(full)
        for env, channel in np.ndindex(shape):
            index = env, channel
            precision, information = [], []
            if state is not None and not reset[env] and state.initialized[index]:
                mean[index] = state.estimate[index]
                variance[index] = state.variance[index]
                initialized[index] = True
                if active[env]:
                    variance[index] += float(dt[index]) * float(rate[channel])
                precision.append(1 / variance[index])
                information.append(mean[index] / variance[index])
            if not active[env]:
                continue
            for source, reading in enumerate(obs[index]):
                key = env, channel, source
                if valid[key] and math.isfinite(reading):
                    count[index] += 1
                    weights[key] = 1 / float(noise[key])
                    contribution[key] = (float(reading) - float(bias[channel, source])) / float(noise[key])
                    precision.append(weights[key])
                    information.append(contribution[key])
            if count[index]:
                initialized[index] = True
                variance[index] = 1 / math.fsum(precision)
                mean[index] = math.fsum(information) / math.fsum(precision)
                weights[index] *= variance[index]
                contribution[index] *= variance[index]
        state = result.state
        _check(state.estimate, mean, dtype)
        _check(state.variance, variance, dtype)
        _check(result.weights, weights, dtype)
        _check(result.contribution, contribution, dtype)
        np.testing.assert_array_equal(state.initialized, initialized, strict=True)
        np.testing.assert_array_equal(result.count, count, strict=True)
        np.testing.assert_array_equal(result.weights[weights == 0], 0)
        np.testing.assert_array_equal(result.contribution[weights == 0], 0)
        np.testing.assert_array_equal(state.estimate[~active], mean[~active])
        np.testing.assert_array_equal(state.variance[~active], variance[~active])


@pytest.mark.parametrize(('name', 'bad'), [
    ('observation', np.ones((1, 2))), ('observation', np.ones((1, 2, 3), int)),
    ('dt', -1), ('dt', np.inf), ('dt', [1, 2, 3]), ('process_variance', -1), ('process_variance', np.nan),
    ('measurement_variance', 0), ('measurement_variance', -1), ('measurement_variance', np.nan),
    ('measurement_variance', np.inf), ('bias', np.inf), ('bias', [1, 2]), ('active', [1]),
    ('reset', [True, False]), ('valid', np.ones((1, 2), bool)),
])
def test_invalid_input(name, bad):
    args = dict(observation=np.full((1, 2, 3), np.nan), dt=1, process_variance=0, bias=0, measurement_variance=1)
    args[name] = bad
    with pytest.raises(ValueError):
        scalar_observation_fusion(**args)


@pytest.mark.parametrize('bad', [-1, np.inf, np.nan])
def test_invalid_state_variance(bad):
    state = FusionState(np.zeros((1, 1)), np.array([[bad]], float), np.ones((1, 1), bool))
    with pytest.raises(ValueError, match='variance'):
        scalar_observation_fusion(np.ones((1, 1, 1)), 1, 0, 0, 1, state=state)


def _compile(kernel, args, folder):
    from nki import _config

    from neuron_sim.sensors.models.scalar_observation_fusion import kernel as device

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= device.conv.CAPACITY
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return first, replay


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    program = None
    replay = None

    def run(kernel, *args):
        nonlocal program, replay
        if program is None:
            program = kernel
        assert kernel.shapes == program.shapes == tuple(arg.shape for arg in args)
        assert kernel.dtypes == tuple(arg.dtype for arg in args)
        if request.param == 'nki':
            outputs = program.simulate_batch(*args)
        elif replay is None:
            outputs, replay = _compile(program, args, tmp_path)
        else:
            outputs = replay(*args)
        for index, output in enumerate(outputs):
            assert output.dtype == (np.int32 if index in (2, 5) else np.float32)
            assert output.shape == args[0 if index in (3, 4) else 1].shape
        assert np.isin(outputs[2], [0, 1]).all()
        return outputs

    yield run
    assert program is not None


def _compare(actual, expected):
    from neuron_sim.sensors.models.scalar_observation_fusion import kernel as device

    for name, result, target in zip(device.BINDING.writes, (*actual.state, *actual[1:]),
                                    (*expected.state, *expected[1:]), strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(result, target, strict=True)
            continue
        np.testing.assert_array_equal(result[target == 0], 0.)
        error = abs(result.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(np.float64))))
        assert ratio.max(initial=0.) <= 1., name


def _frame(launch, obs, dt, rate, bias, noise, history=(None, None), **options):
    from neuron_sim.sensors.models.scalar_observation_fusion import kernel as device

    args = (np.asarray(obs, np.float32), dt, rate, bias, noise)
    previous, baseline = history
    expected = reference(*args, state=baseline, **options)
    actual = device.scalar_observation_fusion(*args, state=previous, launch=launch, **options)
    _compare(actual, expected)
    if previous is not None:
        reset = options.get('reset', np.zeros(len(obs), bool))
        frozen = ~options.get('active', np.ones(len(obs), bool)) & ~reset
        for current, old in zip(actual.state, previous, strict=True):
            np.testing.assert_array_equal(current[frozen], old[frozen], strict=True)
        held = (expected.count == 0) & previous.initialized & ~reset[:, None]
        np.testing.assert_array_equal(actual.state.estimate[held], previous.estimate[held], strict=True)
    return actual.state, expected.state


@pytest.mark.simulator
def test_heterogeneous(launch):
    history = _frame(launch, [[[11, -2]]], 0.5, 2, [1, 2], [2, 8])
    np.testing.assert_array_equal(history[0].estimate, np.array([[7.2]], np.float32))
    _frame(launch, [[[2, 14]]], 0.25, 2, 0, [1, 2], history)


@pytest.mark.simulator
def test_missing_and_recovery(launch):
    missing = [[[np.inf, np.nan, -np.inf]]]
    history = _frame(launch, missing, 1, 3, 0, 1)
    history = _frame(launch, [[[8, 900, np.nan]]], 0, 1, 2, 3, history, valid=[[[True, False, True]]])
    history = _frame(launch, missing, 2, 2, 0, 1, history)
    history = _frame(launch, [[[9, 4, 1]]], 0.5, 2, 0, 9, history, valid=np.zeros((1, 1, 3), bool))
    np.testing.assert_array_equal(history[0].variance, [[8]])
    _frame(launch, [[[np.nan, 8, -np.inf]]], 1, 2, -4, 2, history)


@pytest.mark.simulator
def test_reset_and_freeze(launch):
    initial = FusionState(np.arange(1, 5, dtype=np.float32)[:, None], np.ones((4, 1), np.float32),
                          np.ones((4, 1), bool))
    state, _ = _frame(launch, np.full((4, 1, 1), 9), 1, 2, 1, 3, (initial, initial),
                      reset=np.array([False, True, True, False]), active=np.array([False, False, True, True]))
    np.testing.assert_array_equal(state.estimate[:, 0], [1, 0, 8, 6])


@pytest.mark.simulator
@pytest.mark.parametrize('sources', [0, 2])
def test_exact_prior(launch, sources):
    initial = FusionState(np.full((7, 2), 4, np.float32), np.zeros((7, 2), np.float32), np.ones((7, 2), bool))
    history = _frame(launch, np.ones((7, 2, sources)), [0, 2], 3, 0, 1, (initial, initial))
    np.testing.assert_array_equal(history[0].estimate[:, 0], 4.)


@pytest.mark.simulator
def test_dynamic_tail(launch):
    rng = np.random.default_rng(155)
    shape = (129, 3, 5)
    history = None, None
    for step in range(4):
        obs = rng.normal(size=shape).astype(np.float32)
        obs[..., step] = np.nan
        history = _frame(launch, obs, rng.uniform(0, 2, shape[:2]), rng.uniform(0, 1, shape[:2]),
                         rng.normal(size=shape[1:]), np.exp(rng.uniform(-6, 6, shape)), history,
                         valid=rng.random(shape) > 0.3, active=np.arange(129) % 7 != step + 1,
                         reset=np.arange(129) % 11 == step)


@pytest.mark.simulator
def test_wrong_weight(launch, monkeypatch):
    from neuron_sim.sensors.models.scalar_observation_fusion import kernel as device

    original = device.emit

    def wrong(cx, model, constants):
        original(cx, model, constants)
        weights = cx.fields['weights']
        cx.issue('scale', weights, weights, 0.5)

    monkeypatch.setattr(device, 'emit', wrong)
    with pytest.raises(AssertionError, match='weights'):
        _frame(launch, [[[11, -2]]], 0.5, 2, [1, 2], [2, 8])
