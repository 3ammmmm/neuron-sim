"""Closed-form and independent chronological checks for control interpolation, then independent three-frame feedback through NKI and compiled trn2 programs.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.core.action_interpolation.reference import ACTIVE, BEFORE, DONE, interpolate
from neuron_sim.actuation.core.action_interpolation.reference import interpolate as reference
from tests.support import compiled

CASES = pytest.mark.parametrize('case,nenv,width', [
    ('repeat', 1, 1), ('interrupt', 7, 3), ('reset', 13, 4),
    ('instant', 7, 2), ('empty', 7, 0), ('mixed', 129, 5),
])
MODES = pytest.mark.parametrize('mode', ['linear', 'smooth'])
BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("mode", ["linear", "smooth"])
def test_piecewise(dtype, mode):
    time = np.array([-2, 0, 1, 2, 3, 4, 7], dtype=dtype)
    current = np.tile(np.array([-8, 16], dtype=dtype), (7, 1))
    target = -current
    weights = [0, 0, 0.25, 0.5, 0.75, 1, 1] if mode == "linear" else [0, 0, 5 / 32, 0.5, 27 / 32, 1, 1]
    result = interpolate(current, target, time, time * 0, np.full_like(time, 4), mode=mode)
    expected = current * (1 - 2 * np.array(weights, dtype=dtype)[:, None])
    np.testing.assert_array_equal(result.ctrl, expected, strict=True)
    np.testing.assert_array_equal(result.phase, [BEFORE, ACTIVE, ACTIVE, ACTIVE, ACTIVE, DONE, DONE])


def test_instant_step_and_exact_holds(dtype):
    current = np.array([[-0.0, 1e8]] * 5, dtype=dtype)
    target = np.array([[1, -0.0]] * 5, dtype=dtype)
    time = np.array([1, 2, 3, 2, 4], dtype=dtype)
    start = np.full_like(time, 2)
    end = np.array([2, 2, 2, 4, 4], dtype=dtype)
    with np.errstate(all="raise"):
        result = interpolate(current, target, time, start, end)
    assert result.ctrl.tobytes() == np.where([[True], [False], [False], [True], [False]], current, target).tobytes()
    np.testing.assert_array_equal(result.phase, [BEFORE, DONE, DONE, ACTIVE, DONE])


@pytest.mark.parametrize("mode", ["linear", "smooth"])
def test_interrupt_from_actual_output(dtype, mode):
    start = np.zeros(2, dtype=dtype)
    end = start + 8
    target = np.array([[16], [-16]], dtype=dtype)
    first = interpolate(target * 0, target, start + 4, start, end, mode=mode)
    np.testing.assert_array_equal(first.ctrl, [[8], [-8]])
    target[0] = -8
    start[0] = 4
    second = interpolate(first.ctrl, target, np.full_like(start, 4), start, end, mode=mode, history=first.history)
    np.testing.assert_array_equal(second.ctrl, [[8], [-8]])
    np.testing.assert_array_equal(second.history.origin, [[8], [0]])
    third = interpolate(second.ctrl, target, np.full_like(start, 6), start, end, mode=mode, history=second.history)
    np.testing.assert_array_equal(third.ctrl, [[0], [-12 if mode == "linear" else -13.5]])


def test_reset_and_rewind(dtype):
    start = np.zeros(3, dtype=dtype)
    target = np.full((3, 1), 12, dtype=dtype)
    first = interpolate(target * 0, target, start + 2, start, start + 4)
    current = first.ctrl.copy()
    current[[0, 2]] = -4
    time = np.array([1, 3, 0], dtype=dtype)
    with pytest.raises(ValueError, match="rewind"):
        interpolate(current, target, time, start, start + 4, history=first.history, reset_ids=[2])
    result = interpolate(current, target, time, start, start + 4, history=first.history, reset_ids=[2, 0])
    np.testing.assert_array_equal(result.ctrl, [[0], [9], [-4]])
    np.testing.assert_array_equal(result.history.origin, [[-4], [0], [-4]])
    np.testing.assert_array_equal(first.history.origin, target * 0)


@pytest.mark.parametrize("nenv,width", [(1, 1), (7, 0), (7, 3), (129, 5)])
@pytest.mark.parametrize("mode", ["linear", "smooth"])
def test_independent_timeline(dtype, mode, nenv, width):
    rng = np.random.default_rng(401)
    rows = np.arange(nenv)
    current = rng.uniform(-1, 1, (nenv, width)).astype(dtype)
    target = rng.uniform(-1, 1, current.shape).astype(dtype)
    time = (rows % 4).astype(dtype)
    start = (rows % 5).astype(dtype)
    end = start + (rows % 11).astype(dtype)
    expected = current.astype(np.float64)
    anchors = expected.copy()
    history = None
    peak = 0.0
    for step in range(15):
        time += ((rows + step) % 3).astype(dtype)
        reset = (rows + step) % 13 == 0
        time[reset] = 0
        current[reset] = expected[reset] = -0.5
        retarget = (rows + step) % 5 == 1
        target[retarget] *= -1
        reschedule = (rows + step) % 7 == 2
        start[reschedule] = time[reschedule] + 1
        end[reschedule] = start[reschedule] + 7
        result = interpolate(current, target, time, start, end, mode=mode, history=history, reset_ids=rows[reset])
        holding = (time <= start) & (time < end)
        assert result.ctrl[holding].tobytes() == result.history.origin[holding].tobytes()
        assert result.ctrl[time >= end].tobytes() == target[time >= end].tobytes()
        for row in rows:
            if reset[row] or reschedule[row] or (retarget[row] and width):
                anchors[row] = expected[row]
            now, left, right = map(float, (time[row], start[row], end[row]))
            if now < left:
                phase, fraction = BEFORE, 0.0
            elif now >= right:
                phase, fraction = DONE, 1.0
            else:
                phase = ACTIVE
                fraction = (now - left) / (right - left)
                if mode == "smooth":
                    fraction = 3 * fraction**2 - 2 * fraction**3
            assert result.phase[row] == phase
            for col in range(width):
                expected[row, col] = (1 - fraction) * anchors[row, col] + fraction * float(target[row, col])
        for actual, ref in ((result.ctrl, expected), (result.history.origin, anchors)):
            assert actual.dtype == dtype and actual.shape == ref.shape
            ratio = abs(actual - ref) / ((abs(ref) + 1) * 16 * np.finfo(dtype).eps)
            peak = max(peak, ratio.max(initial=0))
            assert np.all(ratio <= 1)
        for actual, source in zip(result.history[1:], (target, start, end, time), strict=True):
            np.testing.assert_array_equal(actual, source, strict=True)
            assert not np.shares_memory(actual, source)
        current, history = result.ctrl, result.history


@pytest.mark.parametrize("ids,error", [([-1], IndexError), ([1], IndexError), ([0.5], ValueError), ([[0]], ValueError)])
def test_bad_reset_ids(dtype, ids, error):
    time = np.zeros(1, dtype=dtype)
    ctrl = time[:, None]
    with pytest.raises(error, match="reset_ids"):
        interpolate(ctrl, ctrl, time, time, time, reset_ids=ids)


@pytest.mark.parametrize("invalid", ["mode", "interval", "precision", "shape", "nonfinite"])
def test_bad_command(dtype, invalid):
    time = np.zeros(2, dtype=dtype)
    ctrl = time[:, None]
    target = ctrl.astype(np.float16) if invalid == "precision" else ctrl
    start = time[:, None] if invalid == "shape" else time
    end = time - 1 if invalid == "interval" else time + 1
    if invalid == "nonfinite":
        end[0] = np.nan
    with pytest.raises(ValueError):
        interpolate(ctrl, target, time, start, end, mode="other" if invalid == "mode" else "linear")


def _compiled(program, data, folder):
    compiler = compiled.namespace()
    chunks = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(path),
                                                simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        chunks.append(outputs)
    values = {}
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        assert all(part.dtype == host.dtype for part in parts)
        values[name] = np.concatenate(parts)[:data.nenv].reshape(host.shape)
    return data.replace(**values)


def _check(actual, expected, frame):
    np.testing.assert_array_equal(actual.phase, expected.phase, strict=True)
    for name in ('target', 'start', 'end', 'time'):
        got, want = getattr(actual.history, name), getattr(expected.history, name)
        np.testing.assert_array_equal(got.view('u4'), want.view('u4'), strict=True, err_msg=name)
    history = expected.history
    done = history.time >= history.end
    holding = (history.time <= history.start) & ~done
    for mask, source in ((done, history.target), (holding, actual.history.origin)):
        np.testing.assert_array_equal(actual.ctrl[mask].view('u4'), source[mask].view('u4'), strict=True)
    for name, got, want in [('ctrl', actual.ctrl, expected.ctrl), ('origin', actual.history.origin, history.origin)]:
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        if not got.size:
            continue
        target = want.astype(np.float64)
        error = abs(got - target)
        ratios = error / (BOUND * (abs(target) + 1))
        env, col = np.unravel_index(ratios.argmax(), ratios.shape)
        assert ratios.max() <= 1, (name, frame, env, col, ratios.max())


def _run(case, nenv, width, mode, folder=None, freeze=False):
    from neuron_sim.actuation.core.action_interpolation import kernel
    from tests.support.kernel_contract_checks import simulator_only

    rng = np.random.default_rng(140 + nenv)
    rows = np.arange(nenv)
    initial = rng.uniform(-1, 1, (nenv, width)).astype('f')
    target = rng.uniform(-1, 1, initial.shape).astype('f')
    start = (rows % 3).astype('f')
    end = start + rng.uniform(5, 9, nenv).astype('f')
    if case == 'instant':
        end[:] = start
        target[0, 0] = -0.
    if case == 'mixed':
        end[::9] = start[::9]
    actual = expected = first = None
    near = 0
    program = kernel.build(width, mode=mode)
    for frame in range(3):
        offset = (0.75, 2.25, 4.5)[frame]
        time = (rows % 3).astype('f') + offset
        reset = rows[:0]
        if case == 'repeat' and frame == 1:
            time[:] = 0.75
        if case == 'instant':
            time -= 1.5
        if case == 'mixed':
            time[1::5] -= 3
            time[2::5] += 4
            time[0] = (-1., 0., 1.)[frame]
            time[3] = (0.5, 1., end[3])[frame]
        if frame == 1:
            target = target.copy()
            start, end = start.copy(), end.copy()
            if case in ('interrupt', 'mixed'):
                target[::4, -1] += 0.875
                start[1::4] -= 0.375
                end[2::4] += 2
                if case == 'mixed':
                    start[4] = time[4]
            if case in ('reset', 'mixed', 'empty'):
                reset = rows[7::8] if case == 'mixed' else rows[::3]
                time[reset] -= 6
        current = initial if actual is None else actual.ctrl.copy()
        baseline = initial if expected is None else expected.ctrl.copy()
        current[reset] = baseline[reset] = -0.625
        history = None if actual is None else actual.history
        if freeze and frame == 2:
            history = first
        expected = reference(baseline, target, time, start, end, mode=mode, reset_ids=reset,
                             history=None if expected is None else expected.history)
        data = kernel.bind(current, target, time, start, end, history=history, reset_ids=reset)
        if folder is None:
            with simulator_only():
                output = program.simulate(data)
        else:
            output = _compiled(program, data, folder / str(frame))
        np.testing.assert_array_equal(output.valid, np.ones(nenv, np.int32), strict=True)
        actual = kernel.result(output, width)
        if frame == 0:
            first = actual.history
            np.testing.assert_array_equal(first.origin.view('u4'), initial.view('u4'))
        if frame == 1:
            np.testing.assert_array_equal(actual.history.origin[reset].view('u4'), current[reset].view('u4'))
            if case == 'mixed':
                np.testing.assert_array_equal(actual.ctrl[4].view('u4'), current[4].view('u4'))
        _check(actual, expected, frame)
        near += np.count_nonzero((abs(time - start) < BOUND * (abs(start) + 1)) |
                                 (abs(time - end) < BOUND * (abs(end) + 1)))
    assert near <= 0.01 * 3 * nenv


@pytest.mark.simulator
@CASES
@MODES
def test_level1(case, nenv, width, mode):
    _run(case, nenv, width, mode)


@pytest.mark.compiled
@CASES
@MODES
def test_level2(case, nenv, width, mode, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    _run(case, nenv, width, mode, tmp_path)


@pytest.mark.simulator
def test_level1_frozen_history_detected():
    with pytest.raises(AssertionError, match='ctrl'):
        _run('interrupt', 7, 3, 'linear', freeze=True)


@pytest.mark.simulator
def test_level1_rewind_requires_reset():
    from neuron_sim.actuation.core.action_interpolation import kernel

    current = np.zeros((7, 2), 'f')
    time = np.ones(7, 'f')
    args = current, current + 1, time, time - 1, time + 1
    previous = kernel.interpolate(*args)
    time[2:4] = 0
    with pytest.raises(ValueError, match='rewind'):
        kernel.interpolate(*args, history=previous.history, reset_ids=[2])
