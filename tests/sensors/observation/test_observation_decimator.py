"""Compare independent frame streams on both CPU validation levels."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_decimator.reference import run


@pytest.fixture(params=("nki", "trn2"))
def launch(request, monkeypatch, tmp_path_factory):
    if request.param == "nki":
        return lambda kernel, args: kernel.simulate_batch(*args)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support.compiled import compile_trn2

    def compiled(kernel, args):
        folder = tmp_path_factory.mktemp("decimator")
        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return result

    return compiled


def _frame(launch, kernel, data, expected):
    batches = []
    for args in kernel.batches(data):
        outputs = launch(kernel, args)
        dtypes = (np.float32, np.int32, np.float32, np.int32)
        for output, width, dtype in zip(outputs, (4, 1, 1, 1), dtypes, strict=True):
            assert output.shape == (128, kernel.G, data.obs.shape[1], width)
            assert output.dtype == dtype
        batches.append(outputs)
    actual = []
    for name, parts, reference in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        field = np.concatenate(parts).reshape(-1, *reference.shape[1:])
        padding = field[data.nenv:]
        field = field[:data.nenv]
        np.testing.assert_array_equal(padding, np.broadcast_to(field[0], padding.shape))
        if reference.dtype == np.float32:
            error = np.abs(field.astype(np.float64) - reference)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(reference.astype(np.float64)) + 1))
            assert ratio.max() <= 1, (name, ratio.max())
        else:
            np.testing.assert_array_equal(field, reference, err_msg=name)
        actual.append(field)
    history, phase, value, valid = actual
    held = ~(data.active[:, None] & data.sample_valid)
    np.testing.assert_array_equal(history[held], expected.history[held])
    np.testing.assert_array_equal(value[valid == 0], 0)
    return history, phase


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("case,nenv,channels,frames", [
    ("impulse", 1, 1, 4), ("continuous", 7, 3, 4), ("coeff", 7, 4, 3),
    ("missing", 7, 5, 3), ("reset", 7, 3, 3), ("switch", 1, 5, 3),
    ("wide_clock", 7, 5, 2), ("tail", 129, 4, 3), ("grouped", 129, 3, 2),
])
def test_stream(launch, case, nenv, channels, frames):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sensors.observation.observation_decimator.kernel import build
    kernel = build(channels=channels, G=2 if case == "grouped" else 1)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    rng = np.random.default_rng(168)
    shape = (nenv, channels)
    env = np.arange(nenv)
    lane = env[:, None] + np.arange(channels)
    history = rng.standard_normal((*shape, 4), dtype=np.float32)
    phase = (lane * 3 + 7).astype(np.int32)
    period = 2 + lane % 4
    coeff = np.broadcast_to(np.array([.35, -.2, .1, -.3, .125], np.float32), (*shape, 5)).copy()
    if case == "impulse":
        history.fill(0)
        phase.fill(0)
        coeff[:] = [.5, .25, .125, -.5, .25]
    if case == "wide_clock":
        phase[:] = [2**31 - 1, 2**24 + 3, 2**30 + 7, 2**31 - 2, 2**24 + 1]
        period[:] = [2**31 - 2, 2**24 + 5, 13, 2**31 - 1, 2**24 + 2]
    ref_history, ref_phase = history.copy(), phase.copy()
    for frame in range(frames):
        obs = rng.standard_normal(shape, dtype=np.float32)
        sample = np.ones(shape, bool)
        active = np.ones(nenv, bool)
        reset = np.zeros(nenv, bool)
        if case == "impulse":
            obs.fill(frame == 0)
        if case == "continuous":
            period.fill(1)
        if case in ("coeff", "tail", "grouped"):
            coeff[:] = rng.uniform(-.4, .4, coeff.shape)
        if case in ("missing", "tail", "grouped"):
            sample = (lane + frame) % 3 != 0
            active = (env + frame) % 5 != 1
            obs[~sample] = np.nan
        if case in ("reset", "tail", "grouped"):
            reset = (env + frame) % 3 == 0
            active[0] = frame != 0
            sample[0, 0] = False
        if case in ("switch", "tail"):
            period = (11, 2, 5)[frame] + lane % 3
        target = lane % period
        if case == "wide_clock":
            target[:] = [1, 2**24 + 3, 0, 2**31 - 2, 2**24]
        expected = run(obs, coeff, period, sample, ref_history, ref_phase,
                       emit_phase=target, active=active, reset=reset)
        data = SimpleNamespace(nenv=nenv, obs=obs, coeff=coeff, period=period, sample_valid=sample,
                               history=history, phase=phase, emit_phase=target, active=active, reset=reset)
        history, phase = _frame(launch, kernel, data, expected)
        ref_history, ref_phase = expected.history, expected.phase
        if case == "impulse":
            assert history[0, 0, 2] == (.5, .5, .25, 0.)[frame]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("signal", ["impulse", "step", "alternating"])
@pytest.mark.parametrize("period,offset", [(1, 0), (3, 2)])
def test_response(dtype, signal, period, offset):
    coeff = np.array([[0.2, 0.13, -0.07, -0.6, 0.11]], dtype)
    inputs = [dtype(0), dtype(0)]
    outputs = inputs.copy()
    history = phase = None
    for tick in range(24):
        inputs.append(dtype({"impulse": int(tick == 0), "step": 1, "alternating": (-1) ** tick}[signal]))
        result = run(np.array([[inputs[-1]]]), coeff, period, [[True]], history, phase, emit_phase=offset)
        forward = sum((coeff[0, lag] * inputs[-1 - lag] for lag in range(3)), dtype(0))
        outputs.append(forward - coeff[0, 3] * outputs[-1] - coeff[0, 4] * outputs[-2])
        due = tick % period == offset
        assert_array_equal(result.history, [[[inputs[-1], inputs[-2], outputs[-1], outputs[-2]]]])
        assert_array_equal(result.phase, [[(tick + 1) % period]])
        assert_array_equal(result.valid, [[due]])
        assert_array_equal(result.value, [[outputs[-1] if due else 0]])
        history, phase = result.history, result.phase


def test_filter_before_sampling(dtype):
    history = phase = None
    for tick in range(10):
        sample = np.array([[(-1) ** tick]], dtype)
        result = run(sample, [[0.25, 0.5, 0.25, 0, 0]], 2, [[True]], history, phase)
        assert_array_equal(result.valid, [[tick % 2 == 0]])
        if tick >= 2 and tick % 2 == 0:
            assert sample.item() == 1
            assert result.value.item() == 0
        history, phase = result.history, result.phase


def test_initial_history_and_period_switch(dtype):
    history = np.array([[[2, 3, 5, 7]]], dtype)
    phase = np.array([[5]], np.int32)
    coeff = [[1, 2, 3, -4, 5]]
    for period, offset, reading, expected, next_phase in [
        (6, 0, 11, 9, 5),
        (3, 2, 11, 9, 0),
        (7, 0, 1, 40, 1),
    ]:
        paused = period == 6
        result = run(np.array([[reading]], dtype), coeff, period, [[True]], history, phase,
                     emit_phase=offset, active=[not paused])
        assert_array_equal(result.phase, [[next_phase]])
        assert_array_equal(result.valid, [[not paused]])
        assert_array_equal(result.value, [[0 if paused else expected]])
        history, phase = result.history, result.phase


def test_reset_precedes_pause_and_missing(dtype):
    obs = np.array([[np.nan, np.inf], [4, np.nan], [np.nan, np.inf]], dtype)
    history = np.full((3, 2, 4), 7, dtype)
    phase = np.full((3, 2), 5)
    with np.errstate(all="raise"):
        result = run(obs, [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], 2,
                     [[True, True], [True, False], [False, False]], history, phase,
                     active=[False, True, True], reset=[True, True, False])
    expected = np.zeros_like(history)
    expected[1, 0, 0] = 4
    expected[2] = 7
    assert_array_equal(result.history, expected)
    assert_array_equal(result.phase, [[0, 0], [1, 0], [5, 5]])
    assert_array_equal(result.valid, [[False, False], [True, False], [False, False]])
    assert_array_equal(result.value, np.zeros_like(obs))
    assert_array_equal(history, 7)
    assert_array_equal(phase, 5)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_mixed_streams(dtype, nenv):
    rng = np.random.default_rng(68)
    shape = (nenv, 4)
    streams = {index: [(dtype(0), dtype(0))] * 2 for index in np.ndindex(shape)}
    clocks = np.zeros(shape, np.int64)
    history = np.zeros((*shape, 4), dtype)
    phase = clocks.copy()
    for tick in range(20):
        obs = rng.normal(size=shape).astype(dtype)
        coeff = rng.uniform(-0.4, 0.4, (*shape, 5)).astype(dtype)
        periods = np.array([1, 2, 5, 7]) if tick < 10 else rng.integers(1, 6, shape)
        offsets = periods - 1
        active = rng.random(nenv) > 0.15
        present = rng.random(shape) > 0.2
        reset = rng.random(nenv) < 0.08
        reset[-1] = tick in (6, 7, 16)
        obs[~present] = np.nan
        order = rng.permutation(nenv)
        shared = periods.ndim == 1
        result = run(obs[order], coeff[order], periods if shared else periods[order], present[order],
                     history[order], phase[order], emit_phase=offsets if shared else offsets[order],
                     active=active[order], reset=reset[order])
        expected = np.empty_like(history)
        values = np.zeros_like(obs)
        valid = np.zeros(shape, bool)
        for index, stream in streams.items():
            env, channel = index
            if reset[env]:
                stream[:] = [(dtype(0), dtype(0))] * 2
                clocks[index] = 0
            if active[env] and present[index]:
                weights = coeff[index]
                output = weights[0] * obs[index]
                for lag in (1, 2):
                    output += weights[lag] * stream[-lag][0]
                for lag in (1, 2):
                    output -= weights[2 + lag] * stream[-lag][1]
                stream.append((obs[index], output))
                period = periods[channel] if shared else periods[index]
                clocks[index] %= period
                clocks[index] += 1
                if clocks[index] == period:
                    values[index] = output
                    valid[index] = True
                    clocks[index] = 0
            expected[index] = stream[-1][0], stream[-2][0], stream[-1][1], stream[-2][1]
        for actual, reference in zip(result, (expected, clocks, values, valid), strict=True):
            assert_array_equal(actual, reference[order], strict=True)
        history[order], phase[order] = result.history, result.phase


@pytest.mark.parametrize("invalid", [
    {"period": 0}, {"period": -1}, {"period": 1.5}, {"emit_phase": 2}, {"phase": [[-1]]},
    {"sample_valid": [[1]]}, {"reset": [0]}, {"active": [[True]]}, {"coeff": [[1, 2]]},
    {"history": np.zeros((1, 1, 4), np.float32)},
])
def test_invalid_inputs(invalid):
    args = dict(obs=np.ones((1, 1)), coeff=np.ones((1, 5)), period=2, sample_valid=[[True]])
    with pytest.raises(ValueError):
        run(**(args | invalid))
