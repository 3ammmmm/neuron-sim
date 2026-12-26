"""Independent scalar interval and execution-log checks for action shaping, then the same runtime frames checked before and after trn2 lowering.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.core.action_slew_profile import reference as numpy_ref
from neuron_sim.actuation.core.action_slew_profile.reference import run
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scalar(target, elapsed, log, channel, bounds, rate, accel):
    last = log[-1][0][channel]
    speed = (last - log[-2][0][channel]) / log[-1][1] if len(log) > 1 else last.dtype.type(0)
    lower, upper = bounds
    slow, fast = last - elapsed * rate, last + elapsed * rate
    brake = last + elapsed * (speed - accel * elapsed)
    boost = last + elapsed * (speed + accel * elapsed)
    for left, right in ((slow, fast), (brake, boost)):
        if left > upper:
            lower = upper
        elif right < lower:
            upper = lower
        else:
            lower, upper = max(lower, left), min(upper, right)
    flags = 0 if brake <= target <= boost else 4
    candidate = min(max(target, brake), boost)
    if not slow <= candidate <= fast:
        flags |= 2
    candidate = min(max(candidate, slow), fast)
    if not bounds[0] <= candidate <= bounds[1]:
        flags |= 1
    return min(max(target, lower), upper), flags


@pytest.mark.parametrize("nenv,nu", [(1, 3), (7, 1), (129, 5), (7, 0)])
def test_async_execution_log(dtype, nenv, nu):
    rng = np.random.default_rng(6601 + nenv)
    history = np.zeros((nenv, 2, nu), dtype=dtype)
    previous = np.zeros(nenv, dtype=dtype)
    logs = [[(np.zeros(nu, dtype=dtype), dtype(0))] for _ in range(nenv)]
    bounds = rng.uniform(0.2, 2, (nu, 2)).astype(dtype) * np.array([-1, 1], dtype=dtype)
    for step in range(24):
        ctrl = rng.normal(0, 4, (nenv, nu)).astype(dtype)
        rate = rng.uniform(0, 5, ctrl.shape).astype(dtype)
        accel = rng.uniform(0, 12, ctrl.shape).astype(dtype)
        active = rng.random(nenv) > 0.25
        elapsed = rng.uniform(0.02, 1, nenv).astype(dtype)
        elapsed[~active] = 0
        ids = np.flatnonzero((np.arange(nenv) + step) % 11 == 3)
        if nenv == 129 and step == 9:
            ids = np.array([128, 0, 63])
        for row in ids:
            logs[row] = [(np.zeros(nu, dtype=dtype), dtype(0))]
        expected = np.zeros_like(history)
        flags = np.zeros(ctrl.shape, dtype=np.uint8)
        intervals = np.zeros_like(previous)
        for row, log in enumerate(logs):
            if active[row]:
                action = np.empty(nu, dtype=dtype)
                for channel in range(nu):
                    action[channel], flags[row, channel] = scalar(
                        ctrl[row, channel],
                        elapsed[row],
                        log,
                        channel,
                        bounds[channel],
                        rate[row, channel],
                        accel[row, channel],
                    )
                log.append((action, elapsed[row]))
            expected[row, 1], intervals[row] = log[-1]
            if len(log) > 1:
                expected[row, 0] = log[-2][0]
        inputs = ctrl, elapsed, history, previous, bounds, rate, accel
        for array in (*inputs, active, ids):
            array.setflags(write=False)
        result = run(*inputs, active=active, reset_ids=ids)
        for actual, reference in zip(result, (expected[:, 1], flags, expected, intervals), strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True)
        assert not np.shares_memory(result.ctrl, result.history)
        history, previous = result.history, result.previous_dt


def test_step_reverse_unequal_intervals(dtype):
    history = np.zeros((1, 2, 1), dtype=dtype)
    previous = np.zeros(1, dtype=dtype)
    for command, elapsed, expected in [(20, 0.5, 0.5), (20, 1, 3.5), (-20, 0.25, 4.125), (-20, 2, 1.125)]:
        result = run(np.array([[command]], dtype=dtype), [elapsed], history, previous, [[-50, 50]], 10, 2)
        np.testing.assert_array_equal(result.ctrl, [[expected]])
        np.testing.assert_array_equal(result.flags, [[4]])
        np.testing.assert_array_equal(result.history[:, 0], history[:, 1])
        np.testing.assert_array_equal(result.history[:, 1], [[expected]])
        history, previous = result.history, result.previous_dt


@pytest.mark.parametrize(
    "older,last,target,bounds,rate,accel,expected,flags",
    [
        (0, 0, 1, (-1, 1), 1, 1, 1, 0),
        (0, 0, -2, (-1, 1), 3, 4, -1, 1),
        (0, 0, 4, (-5, 5), 2, 8, 2, 2),
        (0, 0, -8, (-1, 1), 2, 3, -1, 7),
        (-4, 0, -3, (-5, 5), 1, 0, 1, 6),
        (4, 0, 0, (-0.5, 2), 1, 0, -0.5, 7),
        (5, 5, -8, (-2, 1), 1, 20, 1, 3),
        (-3, -3, 5, (1, 2), 0, 0, 1, 5),
        (0, 1, -1, (-2, 1), 3, 0, 1, 5),
        (1, 0, -1, (0, 0), 0, 4, 0, 2),
    ],
)
def test_priority_and_sources(dtype, older, last, target, bounds, rate, accel, expected, flags):
    history = np.array([[[older], [last]]], dtype=dtype)
    result = run(np.array([[target]], dtype=dtype), [1], history, [1], [bounds], rate, accel)
    np.testing.assert_array_equal(result.ctrl, [[expected]])
    np.testing.assert_array_equal(result.flags, [[flags]])
    np.testing.assert_array_equal(result.history, [[[last], [expected]]])


def test_held_flag_differs_from_a_clean_and_a_paused_row(dtype):
    history = np.zeros((3, 2, 1), dtype=dtype)
    ctrl = np.array([[0], [np.inf], [0]], dtype=dtype)
    result = run(ctrl, [1, 1, 0], history, [0, 0, 0], [[-1, 1]], 1, 1, active=[True, True, False])
    np.testing.assert_array_equal(result.flags[:, 0], [0, numpy_ref.HELD, 0])
    assert numpy_ref.HELD & (numpy_ref.AMPLITUDE | numpy_ref.RATE | numpy_ref.ACCELERATION) == 0


def test_reset_before_pause_and_resume(dtype):
    history = np.arange(1, 9, dtype=dtype).reshape(4, 2, 1)
    ctrl = np.array([[np.nan], [np.nan], [20], [20]], dtype=dtype)
    result = run(
        ctrl,
        [0, 0, 0.5, 1],
        history,
        [2, 2, 2, 2],
        [[-20, 20]],
        [10],
        [1],
        active=[False, False, True, True],
        reset_ids=[2, 0, 2],
    )
    np.testing.assert_array_equal(result.history[:, :, 0], [[0, 0], [3, 4], [0, 0.25], [8, 9.5]])
    np.testing.assert_array_equal(result.previous_dt, [0, 2, 0.5, 1])
    np.testing.assert_array_equal(result.flags[:, 0], [0, 0, 4, 4])
    resumed = run(np.zeros_like(ctrl), [1] * 4, result.history, result.previous_dt, [[-20, 20]], 10, 0)
    np.testing.assert_array_equal(resumed.ctrl[:, 0], [0, 4.5, 0.75, 11])


@pytest.mark.parametrize(
    "field,value",
    [
        ("dt", [0]),
        ("dt", [np.nan]),
        ("previous_dt", [-1]),
        ("ctrlrange", [[3, 2]]),
        ("max_rate", -1),
        ("max_accel", np.nan),
        ("active", [1]),
        ("reset_ids", [0.5]),
        ("history", np.zeros((1, 1, 1))),
        ("ctrl", np.array([[1]])),
    ],
)
def test_invalid_input(field, value):
    args = dict(
        ctrl=np.ones((1, 1)),
        dt=[1],
        history=np.zeros((1, 2, 1)),
        previous_dt=[0],
        ctrlrange=[[-1, 1]],
        max_rate=1,
        max_accel=1,
    )
    args[field] = value
    with pytest.raises(ValueError):
        run(**args)


@pytest.fixture(params=("nki", pytest.param("trn2", marks=pytest.mark.compiled)))
def launch(request, monkeypatch, tmp_path):
    if request.param == "nki":
        return lambda program, *args: program.simulate_batch(*args)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    compiler = compiled_support.namespace()["compile_trn2"]
    batches = count()

    def compiled(program, *args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiler(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _frame_with_bad_rows(dtype=np.float32):
    """Four rows: a NaN command, an infinite history, a NaN history cleared by its reset, a finite row."""
    ctrl = np.array([[np.nan, 1.0], [2.0, -2.0], [3.0, 0.5], [4.0, -4.0]], dtype)
    history = np.zeros((4, 2, 2), dtype)
    history[:, 1] = 0.25
    history[1, 0, 1] = np.inf
    history[2] = np.nan
    previous = np.array([0.5, 0.5, np.nan, 0.5], dtype)
    return ctrl, np.full(4, 0.5, dtype), history, previous, [[-1, 1], [-3, 3]], 2.0, 4.0


def test_non_finite_row_is_held_and_the_rest_runs(dtype):
    ctrl, dt, history, previous, bounds, rate, accel = _frame_with_bad_rows(dtype)
    result = run(ctrl, dt, history, previous, bounds, rate, accel, reset_ids=[2])
    good = run(ctrl[3:], dt[3:], history[3:], previous[3:], bounds, rate, accel)
    for held in (0, 1):
        np.testing.assert_array_equal(result.history[held], history[held])
        np.testing.assert_array_equal(result.ctrl[held], history[held, 1])
        np.testing.assert_array_equal(result.flags[held], numpy_ref.HELD)
        assert result.previous_dt[held] == previous[held]
    assert np.all(np.isfinite(result.history[2])) and result.previous_dt[2] == dt[2]
    assert np.all(result.flags[2:] < numpy_ref.HELD)
    for actual, expected in zip(result, good, strict=True):
        np.testing.assert_array_equal(actual[3:], expected)


@pytest.mark.simulator
def test_non_finite_row_is_the_same_on_cpu_and_simulator():
    from neuron_sim import ops

    args = _frame_with_bad_rows()
    expected = ops.run("action_slew_profile", *args, reset_ids=[2], device="cpu")
    actual = ops.run("action_slew_profile", *args, reset_ids=[2], device="simulator")
    for name in ("ctrl", "history", "previous_dt"):
        reference = getattr(expected, name)
        np.testing.assert_allclose(actual[name], reference, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_array_equal(np.asarray(actual["flags"]).astype(np.int64), expected.flags.astype(np.int64))


@pytest.mark.simulator
@pytest.mark.parametrize(
    "field,value,match",
    [
        ("max_rate", -1.0, "nonnegative"),
        ("max_accel", -1.0, "nonnegative"),
        ("max_accel", np.nan, "nonnegative"),
        ("ctrlrange", [[3, 2]], "ordered bounds"),
        ("ctrlrange", [[np.inf, np.inf]], "ordered bounds"),
        ("dt", np.zeros(1, np.float32), "active dt"),
        ("dt", np.full(1, np.nan, np.float32), "active dt"),
        ("previous_dt", -np.ones(1, np.float32), "previous_dt"),
        ("ctrl", np.ones(1, np.float32), "float32 commands"),
    ],
)
def test_bind_refuses_what_the_reference_refuses(field, value, match):
    from neuron_sim import ops

    args = dict(
        ctrl=np.ones((1, 1), np.float32),
        dt=np.ones(1, np.float32),
        history=np.zeros((1, 2, 1), np.float32),
        previous_dt=np.zeros(1, np.float32),
        ctrlrange=[[-1, 1]],
        max_rate=1.0,
        max_accel=1.0,
    )
    args[field] = value
    with pytest.raises(ValueError, match=match):
        ops.run("action_slew_profile", device="simulator", **args)
    if field != "ctrl":
        with pytest.raises(ValueError, match=match):
            ops.run("action_slew_profile", device="cpu", **args)


def _check(program, launch, expected, *args, **kwargs):
    from neuron_sim.actuation.core.action_slew_profile import kernel as slew

    data = slew.bind(*args, **kwargs)
    chunks = {name: [] for name in program.output_names}
    for batch in program.batches(data):
        arrays = launch(program, *batch)
        if not isinstance(arrays, tuple):
            arrays = (arrays,)
        for name, array in zip(chunks, arrays, strict=True):
            assert array.dtype == (np.int32 if name == "flags" else np.float32)
            if name == "flags":
                assert np.all((array >= 0) & (array <= 15))
            chunks[name].append(array.reshape(128 * program.G, *getattr(data, name).shape[1:]))
    result = data.replace(
        **{name: np.concatenate(parts)[: data.nenv].astype(getattr(data, name).dtype) for name, parts in chunks.items()}
    )
    for name in program.writes:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype
        if name in ("flags", "previous_dt"):
            np.testing.assert_array_equal(actual, reference)
        else:
            error = np.abs(actual.astype(np.float64) - reference)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64))))
            assert np.all(ratio <= 1), f"{name}: max_abs={error.max(initial=0)}, max_ratio={ratio.max(initial=0)}"
        np.testing.assert_array_equal(actual[~data.active], reference[~data.active])
    np.testing.assert_array_equal(result.ctrl, result.history[:, 1])
    fixed = (expected.flags & numpy_ref.AMPLITUDE) != 0
    np.testing.assert_array_equal(result.ctrl[fixed], expected.ctrl[fixed])
    np.testing.assert_array_equal(result.history[data.reset, 0], 0)
    np.testing.assert_array_equal(
        result.history[:, 0][data.active & ~data.reset], data.history[:, 1][data.active & ~data.reset]
    )
    return result


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,nu", [(1, 1), (7, 0), (7, 5), (129, 3)])
def test_mixed_frame(launch, nenv, nu):
    from neuron_sim.actuation.core.action_slew_profile import kernel as slew

    rng = np.random.default_rng(166 + nenv)
    ctrl = rng.uniform(-5, 5, (nenv, nu)).astype(np.float32)
    history = rng.uniform(-1, 1, (nenv, 2, nu)).astype(np.float32)
    previous = rng.uniform(0.2, 1, nenv).astype(np.float32)
    previous[::7] = 0
    if nenv > 1:
        history[[1, 3]] = np.nan
        previous[[1, 3]] = np.nan
    dt = rng.uniform(0.03, 0.6, nenv).astype(np.float32)
    active = np.arange(nenv) % 4 != 1
    dt[~active] = np.nan
    ctrl[~active] = np.nan
    bounds = np.column_stack((-np.linspace(0.2, 1, nu), np.linspace(0.8, 0.3, nu)))
    rate = rng.uniform(0, 4, ctrl.shape)
    accel = rng.uniform(0, 8, ctrl.shape)
    args = ctrl, dt, history, previous, bounds, rate, accel
    options = dict(active=active, reset_ids=[1, 3, 3] if nenv > 1 else [])
    _check(slew.build(nu), launch, numpy_ref.run(*args, **options), *args, **options)


@pytest.mark.simulator
@pytest.mark.parametrize(
    "older,last,target,bounds,rate,accel,executed,bits",
    [
        (-4, 0, -3, (-5, 5), 1, 0, 1, 6),
        (4, 0, 0, (-0.5, 2), 1, 0, -0.5, 7),
        (5, 5, -8, (-2, 1), 1, 20, 1, 3),
        (-3, -3, 5, (1, 2), 0, 0, 1, 5),
        (0, 0, 1, (-1, 1), 1, 1, 1, 0),
    ],
)
def test_priority(launch, older, last, target, bounds, rate, accel, executed, bits):
    from neuron_sim.actuation.core.action_slew_profile import kernel as slew

    args = (
        np.array([[target]], np.float32),
        [1],
        np.array([[[older], [last]]], np.float32),
        [1],
        [bounds],
        rate,
        accel,
    )
    result = _check(slew.build(1), launch, numpy_ref.run(*args), *args)
    np.testing.assert_array_equal(result.ctrl, [[executed]])
    np.testing.assert_array_equal(result.flags, [[bits]])


@pytest.mark.simulator
def test_reversals(launch):
    from neuron_sim.actuation.core.action_slew_profile import kernel as slew

    program = slew.build(2)
    history = reference_history = np.zeros((7, 2, 2), np.float32)
    previous = reference_previous = np.zeros(7, np.float32)
    for step, elapsed in enumerate((0.5, 1.0, 0.25, 0.75)):
        ctrl = np.tile(np.array([20, -20], np.float32) * (-1) ** step, (7, 1))
        dt = np.full(7, elapsed, np.float32)
        limits = [[-5, 5], [-2, 1 + step]], [10, 1 + step], [2, 6 - step]
        options = dict(active=np.arange(7) != step + 1, reset_ids=[2, 4] if step == 1 else [])
        expected = numpy_ref.run(ctrl, dt, reference_history, reference_previous, *limits, **options)
        result = _check(program, launch, expected, ctrl, dt, history, previous, *limits, **options)
        assert np.all(result.history[0, 1] != ctrl[0])
        history, previous = result.history, result.previous_dt
        reference_history, reference_previous = expected.history, expected.previous_dt
