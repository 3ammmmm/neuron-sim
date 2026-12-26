"""Compare against scalar, absolute-time event lists and continuous solutions.
"""

import math
import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest
expm = pytest.importorskip("scipy.linalg").expm

from neuron_sim import ops  # noqa: E402
from neuron_sim.actuation.core.actuator_multirate_activation import reference as numpy_ref  # noqa: E402
from neuron_sim.actuation.core.actuator_multirate_activation import reference as multirate  # noqa: E402
from tests.support import compiled  # noqa: E402


def _compiled(model, data, directory):
    from neuronxcc.proto import ir_debug_info_pb2

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.core.actuator_multirate_activation import kernel

    compiler = compiled.fresh()
    program = kernel.build(model)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    calls = []

    def launch(*args):
        folder = directory / str(len(calls))
        folder.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        queues = {}
        for path in (folder / 'sg00').glob('debug_info_asm_*.dbg'):
            info = ir_debug_info_pb2.ir_debug_info.FromString(path.read_bytes())
            queues[path.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
        assert queues['DVE'] and queues['Activation'] and queues['Pool']
        log = (folder / 'log-neuron-cc.txt').read_text()
        # The compiler log must report the DMA scan and the ring spill (a missing line raises).
        re.search(r'(\d+) DGE instructions were scanned', log)[1]
        re.search(r'DMA Ring Spill\s*│\s*(\S+)', log)[1]
        calls.append(neff)
        return outputs

    result = program.execute(data, launch)
    assert len(calls) == (data.nenv + 127) // 128
    return result


def _compare(got, want):
    exact = (*got.state[:4], got.sample_count, *got.history[:3])
    reference = (*want.state[:4], want.sample_count, *want.history[:3])
    for actual, expected in zip(exact, reference, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    worst = 0.
    for observed, expected in zip((*got.state[4:], got.actuator_force, *got.history[3:]),
                                  (*want.state[4:], want.actuator_force, *want.history[3:]), strict=True):
        assert observed.shape == expected.shape and observed.dtype == expected.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected.astype(float)))
        ratio = np.abs(observed.astype(float) - expected) / bound
        assert (ratio <= 1).all(), (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
    padding = want.history.start < 0
    for field in got.history[2:]:
        assert (field[padding] == 0).all()
    return worst


def _inputs(case):
    params = dict(ctrl=np.array([[[1], [-1], [.5]]], 'f'), period=4, phase=0, tick_seconds=.125,
                  ctrlrange=[[-1, 1]], actrange=[[-1, 1]], gain=[2], bias=[.25], tau_rise=[0], tau_release=[0])
    if case == 'boundary':
        return params, (4, 1, 3, 4)
    if case == 'no_event':
        params.update(tau_rise=[.5], period=10)
        return params, (1, 9)
    if case == 'large_clock':
        params.update(period=2**24 + 2, phase=2**24 + 1, tick_seconds=1e-6)
        return params, (2**24 + 2,)
    if case == 'projection':
        del params['tau_rise'], params['tau_release']
        params.update(omega=[4], damping=[0], actrange=[[-1, .25]])
        return params, (5,)
    if case == 'full_bank':
        params.update(phase=1, period=2, ctrl=np.linspace(-2, 2, 9, dtype='f').reshape(1, 9, 1),
                      tau_rise=[.25], tau_release=[.125])
        return params, (18,)
    second = case.startswith('second')
    nenv = 129 if case.endswith('tail') else 7
    rng = np.random.default_rng(130 + nenv + second)
    period = rng.integers([2, 3, 7], [4, 6, 11], size=(nenv, 3))
    params.update(ctrl=rng.uniform(-1.5, 1.5, (nenv, 7, 3)).astype('f'), period=period,
                  phase=rng.integers(0, period), tick_seconds=np.float32(1 / 64),
                  ctrlrange=[[-1, 1], [-.5, .75], [-1, .5]], actrange=[[-.25, .25], [-.5, .5], [-.75, .75]],
                  gain=[1.25, -2, .5], bias=[-.2, 0, .125], tau_rise=[.125, .25, 0], tau_release=[.25, .125, .5])
    if second:
        del params['tau_rise'], params['tau_release']
        params.update(omega=[4, 3, 2], damping=[.5, 1, 1.5])
    if case == 'reset_limits':
        params.update(ctrlrange=[[.25, .75], [-1, -.125], [-1, 1]], actrange=[[.5, .5], [-1, -.25], [-1, 1]])
    return params, (9,) if nenv == 129 else (4, 3, 4)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['boundary', 'no_event', 'large_clock', 'projection', 'full_bank', 'first_tail',
                                  'second_tail', 'first_feedback', 'second_feedback', 'reset_limits'])
def test_step(level, case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuator_multirate_activation import kernel

    params, durations = _inputs(case)
    nenv = len(params['ctrl'])
    state = reference = None
    worst = 0.
    for frame, duration in enumerate(durations):
        if case == 'no_event' and frame:
            params['ctrl'] = np.empty((1, 0, 1), 'f')
        ticks = duration + np.arange(nenv) % 2
        reset = [0, 3, 5] if nenv == 7 and frame == 2 else ()
        want = numpy_ref.step(**params, step_ticks=ticks, state=reference, reset_ids=reset)
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'step', lambda *args, **kwargs: pytest.fail('kernel called the reference'))
            inputs = dict(**params, step_ticks=ticks, state=state, reset_ids=reset)
            if level == 'nki':
                with _testing.simulator_only():
                    model, data = kernel.bind(**inputs)
                    got, info = _conv.run_segment(model, data, kernel.BINDING.segment)
                assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
                    'actuator_multirate_activation', 'kernel')
                assert info['instructions']['DMA'] == 5 * ((nenv + 127) // 128)
            else:
                got = _compiled(*kernel.bind(**inputs), tmp_path / str(frame))
        worst = max(worst, _compare(got, want))
        state, reference = got.state, want.state
        if case == 'boundary':
            assert state.cursor.item() == (1, 2, 2, 3)[frame]
            assert state.act.item() == (1, -1, -1, .5)[frame]
        if case == 'projection':
            assert got.history.act[0, 0, 0] == .25 and got.history.act_dot[0, 0, 0] == 0
        if case == 'full_bank':
            assert got.sample_count.item() == 9 and got.history.start.shape[1] == 10


@pytest.mark.simulator
def test_nki_missing_command():
    from neuron_sim.actuation.core.actuator_multirate_activation import kernel

    params, _ = _inputs('boundary')
    with pytest.raises(ValueError, match='missing due command'):
        kernel.step(**params, step_ticks=13)


@cache
def _transition(omega, damping, seconds):
    return expm(np.array([[0., 1.], [-omega**2, -2 * damping * omega]]) * seconds)


def _advance(position, speed, target, seconds, drive, params):
    if 'omega' in params:
        matrix = _transition(float(params['omega'][drive]), float(params['damping'][drive]), seconds)
        offset, speed = matrix @ [position - target, speed]
        position = target + offset
    else:
        tau = float(params['tau_rise' if target > position else 'tau_release'][drive])
        position = target if not tau else target + (position - target) * math.exp(-seconds / tau)
    low, high = map(float, params['actrange'][drive])
    if (position <= low and speed < 0) or (position >= high and speed > 0):
        speed = 0.
    position = min(high, max(low, position))
    force = float(params['gain'][drive]) * position + float(params['bias'][drive])
    return position, speed, force


def _reference(params, clocks, positions, speeds, ticks, reset):
    records = {}
    counts = np.zeros_like(positions, dtype=np.int64)
    next_sample = np.empty_like(counts)
    cursor = np.empty_like(counts)
    for env, drive in np.ndindex(positions.shape):
        start = 0 if env in reset else int(clocks[env])
        stop = start + int(ticks[env])
        if env in reset:
            positions[env, drive] = speeds[env, drive] = 0
        period = int(params['period'][env, drive])
        phase = int(params['phase'][env, drive])
        timeline = list(range(phase, stop + period, period))
        events = [stamp for stamp in timeline if start <= stamp < stop]
        counts[env, drive] = len(events)
        next_sample[env, drive] = timeline[-1]
        cursor[env, drive] = len(timeline) - 1
        boundaries = sorted({start, *events, stop})
        records[env, drive] = []
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            index = sum(stamp <= left for stamp in timeline) - 1
            raw = float(params['ctrl'][env, index, drive]) if index >= 0 else 0.
            low, high = map(float, params['ctrlrange'][drive])
            target = min(high, max(low, raw))
            seconds = (right - left) * float(params['tick_seconds'])
            result = _advance(positions[env, drive], speeds[env, drive], target, seconds, drive, params)
            positions[env, drive], speeds[env, drive], _ = result
            records[env, drive].append((left, right, target, *result))
    clocks[list(reset)] = 0
    clocks += ticks
    width = max(map(len, records.values()))
    history = np.zeros((6, len(clocks), width, positions.shape[1]))
    history[:2] = -1
    last = np.empty((6, *positions.shape))
    for (env, drive), values in records.items():
        history[:, env, :len(values), drive] = np.asarray(values).T
        last[:, env, drive] = values[-1]
    return counts, next_sample, cursor, history, last


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('second', [False, True])
def test_event_timeline(dtype, nenv, second):
    rng = np.random.default_rng(301)
    shape = (nenv, 3)
    period = rng.integers([2, 4, 11], [4, 8, 18], size=shape)
    params = dict(ctrl=rng.uniform(-1.5, 1.5, (nenv, 32, 3)).astype(dtype), period=period,
                  phase=rng.integers(0, period), tick_seconds=dtype(1/64),
                  ctrlrange=np.array([[-1, 1], [-.5, .75], [-1, .5]], dtype),
                  actrange=np.array([[-.25, .25], [-.5, .5], [-.75, .75]], dtype),
                  gain=np.array([1.25, -2, .5], dtype), bias=np.array([-.2, 0, .125], dtype))
    if second:
        params.update(omega=np.array([4, 3, 2], dtype), damping=np.array([.5, 1, 1.5], dtype))
    else:
        params.update(tau_rise=np.array([.125, .25, 0], dtype), tau_release=np.array([.25, .125, .5], dtype))
    clocks = np.zeros(nenv, np.int64)
    positions, speeds = np.zeros(shape), np.zeros(shape)
    state = None
    worst = 0.
    for frame, duration in enumerate([9, 1, 2, 7, 3, 11]):
        ticks = duration + np.arange(nenv) % 2
        reset = tuple(range(0, nenv, 4)) if frame == 3 else ()
        saved = None if state is None else [field.copy() for field in state]
        result = multirate.step(**params, step_ticks=ticks, state=state, reset_ids=reset)
        if saved is not None:
            for field, original in zip(state, saved, strict=True):
                np.testing.assert_array_equal(field, original)
        state = result.state
        counts, event, cursor, history, last = _reference(params, clocks, positions, speeds, ticks, reset)
        for actual, expected in zip((state.time, state.next_sample, state.cursor, result.sample_count),
                                    (clocks, event, cursor, counts), strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
        for actual, expected in zip(result.history[:3], history[:3], strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(state.held_ctrl, last[2])
        for actual, expected in zip((*result.history[3:], state.act, state.act_dot, result.actuator_force),
                                    (*history[3:], *last[3:]), strict=True):
            worst = max(worst, _check(actual, expected, dtype))


def _single(dtype):
    return dict(ctrl=np.array([[[1], [-1], [.5]]], dtype), period=4, phase=0, tick_seconds=.125,
                ctrlrange=[[-1, 1]], actrange=[[-1, 1]], gain=[2], bias=[.25], tau_rise=[0], tau_release=[0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_endpoint_consumed_once(dtype):
    params = _single(dtype)
    state = None
    for duration, count, cursor, target in [(4, 1, 1, 1), (1, 1, 2, -1), (3, 0, 2, -1), (4, 1, 3, .5)]:
        result = multirate.step(**params, step_ticks=duration, state=state)
        state = result.state
        assert result.sample_count.item() == count
        assert state.cursor.item() == cursor
        assert state.next_sample.item() == 4 * cursor
        assert result.history.ctrl.item() == target
        assert state.act.item() == target
        assert result.actuator_force.item() == 2 * target + .25


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_event_continues_response(dtype):
    params = _single(dtype)
    params.update(tau_rise=[.5], period=10)
    state = multirate.step(**params, step_ticks=1).state
    params['ctrl'] = np.empty((1, 0, 1), dtype)
    for elapsed in (4, 7, 10):
        result = multirate.step(**params, step_ticks=3, state=state)
        state = result.state
        assert result.sample_count.item() == 0
        assert state.held_ctrl.item() == 1
        _check(state.act, 1 - math.exp(-elapsed / 4), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_second_order_stop_and_release(dtype):
    params = _single(dtype)
    del params['tau_rise'], params['tau_release']
    params.update(omega=[4], damping=[0], actrange=[[-1, .25]])
    result = multirate.step(**params, step_ticks=5)
    assert result.history.act[0, 0, 0] == .25
    assert result.history.act_dot[0, 0, 0] == 0
    _check(result.state.act, -1 + 1.25 * math.cos(.5), dtype)
    _check(result.state.act_dot, -5 * math.sin(.5), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reset_before_first_sample(dtype):
    params = _single(dtype)
    params.update(phase=3, actrange=[[.5, .5]])
    state = multirate.step(**params, step_ticks=6).state
    assert state.held_ctrl.item() == 1
    result = multirate.step(**params, step_ticks=3, state=state, reset_ids=[0])
    assert result.state.held_ctrl.item() == result.state.cursor.item() == 0
    assert result.state.next_sample.item() == 3
    assert result.state.act.item() == .5
    assert result.actuator_force.item() == 1.25


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(period=0), dict(phase=4), dict(period=1.5), dict(step_ticks=0),
                                   dict(tick_seconds=np.inf), dict(reset_ids=[1]), dict(tau_release=None),
                                   dict(step_ticks=13), dict(period=2**63-1, phase=1)])
def test_invalid_input(dtype, change):
    params = _single(dtype)
    params.update(step_ticks=4)
    params.update(change)
    with pytest.raises(ValueError):
        multirate.step(**params)
