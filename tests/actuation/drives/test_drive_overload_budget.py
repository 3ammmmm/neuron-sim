"""Closed-form reserve trajectories and independent scalar time integration, and both NKI execution levels
compared against independent float32 reserve trajectories."""

import math
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_overload_budget import reference as drive_overload_budget
from neuron_sim.actuation.drives.drive_overload_budget import reference as numpy_ref
from tests.support import compiled

PARAMS = dict(dt=0.5, rated_current=2, peak_current=4, capacity=16, recovery=0.5, torque_constant=0.25)


def step(state, command, **options):
    return drive_overload_budget.run(state, np.asarray(command, dtype=state.dtype), **(PARAMS | options))


def check(result, expected, dtype):
    worst = 0
    for actual, reference in zip(result[:-1], expected[:-1], strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        error = abs(actual.astype(float) - reference)
        ratio = np.max(error / (16 * np.finfo(dtype).eps * (abs(reference) + 1)))
        assert ratio <= 1
        worst = max(worst, ratio)
    np.testing.assert_array_equal(result.limited, expected[-1], strict=True)
    return worst


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_constant_overload(dtype, sign):
    state = np.array([[16]], dtype)
    worst = 0
    for index in range(10):
        before = max(0, 16 - 2.5 * index)
        bound = min(4, math.sqrt(4 + 2 * before))
        current = sign * min(3, bound)
        result = step(state, [[sign * 3]])
        expected = (bound, current, current / 4, max(0, before - 2.5), bound < 3)
        worst = max(worst, check(result, [np.array([[value]]) for value in expected], dtype))
        state = result.budget
    assert state.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_peak_actual_feedback(dtype):
    state = np.full((1, 2), 16, dtype)
    for command, balance in [([100, -50], 10), ([-20, 80], 4)]:
        result = step(state, [command])
        np.testing.assert_array_equal(result.current_limit, 4)
        np.testing.assert_array_equal(result.current, [np.sign(command) * 4])
        np.testing.assert_array_equal(result.actuator_force, [np.sign(command)])
        np.testing.assert_array_equal(result.budget, balance)
        assert result.limited.all()
        state = result.budget


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cooling_and_reuse(dtype):
    state = np.zeros((1, 3), dtype)
    for cycle in range(1, 25):
        result = step(state, [[0, -1, 1]], recovery=[0, 0.5, 1])
        np.testing.assert_array_equal(result.budget, [[0, min(16, cycle * 0.75), min(16, cycle * 1.5)]])
        assert not result.limited.any()
        state = result.budget
    resumed = step(state, [[-10, 10, -10]])
    np.testing.assert_array_equal(resumed.current, [[-2, 4, -4]])
    np.testing.assert_array_equal(resumed.budget, [[0, 10, 10]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_capacity_and_zero_time(dtype):
    state = np.zeros((2, 3), dtype)
    result = step(state, [[9, -9, 1]] * 2, dt=[0, 1], capacity=0, rated_current=[0, 2, 2], peak_current=[3, 4, 2])
    np.testing.assert_array_equal(result.current_limit, [[3, 4, 2], [0, 2, 2]])
    np.testing.assert_array_equal(result.current, [[3, -4, 1], [0, -2, 1]])
    np.testing.assert_array_equal(result.limited, [[True, True, False]] * 2)
    np.testing.assert_array_equal(result.budget, state)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exact_limits(dtype):
    state = np.full((129, 2), 16, dtype)
    state[-1, 1] = 2.5
    command = np.full_like(state, 2)
    command[-1] = [4, -3]
    result = step(state, command)
    assert not result.limited.any()
    np.testing.assert_array_equal(result.current, command)
    np.testing.assert_array_equal(result.budget[-1], [10, 0])
    np.testing.assert_array_equal(result.budget[:-1], state[:-1])
    bounds = np.full_like(state, 4)
    bounds[-1, 1] = 3
    np.testing.assert_array_equal(result.current_limit, bounds)
    near = np.count_nonzero(abs(abs(command) - bounds) < 16 * np.finfo(dtype).eps * (bounds + 1))
    assert near == 2 and near <= state.size * 0.01


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_bypass_and_reset(dtype):
    state = np.array([[np.nan, 2], [3, -0.0], [4, 5]], dtype)
    command = np.array([[np.nan, -9], [10, -10], [9, -9]], dtype)
    original = state.copy()
    result = step(state, command, enabled=[True, False], selected=[True, False, True], reset=[True, True, False])
    np.testing.assert_array_equal(result.current_limit[:2], [[0, np.inf], [np.inf, np.inf]])
    assert np.isinf(result.current_limit[:, 1]).all()
    np.testing.assert_array_equal(result.current[:2], [[0, -9], [10, -10]])
    np.testing.assert_array_equal(result.actuator_force[:, 1], command[:, 1] / 4)
    np.testing.assert_array_equal(result.budget, [[16, 2], [3, 0], [0, 5]])
    np.testing.assert_array_equal(result.limited, [[False, False], [False, False], [True, False]])
    assert state.tobytes() == original.tobytes()
    assert result.budget[1].tobytes() == state[1].tobytes()
    assert not np.shares_memory(result.budget, state)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_rows(dtype):
    rows = np.arange(129)
    state = np.full((129, 2), 8, dtype)
    command = np.broadcast_to(np.array([-8, 8], dtype), state.shape)
    result = step(state, command, dt=(rows % 3) / 8, capacity=[10, 12], selected=rows % 5 != 0,
                  enabled=[True, False], reset=rows % 7 == 0)
    for row in rows:
        if row % 5 == 0:
            expected = (np.inf, -8, -2, 8, False)
        elif row % 7 == 0:
            expected = (0, 0, 0, 10, False)
        else:
            expected = (4, -4, -1, 8 - 1.5 * (row % 3), True)
        assert tuple(field[row, 0] for field in result) == expected
        assert tuple(field[row, 1] for field in result) == (np.inf, 8, 2, 8, False)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_piecewise_integral(dtype, nenv):
    generator = np.random.default_rng(640)
    state = generator.integers(0, 81, (nenv, 3)).astype(dtype) / 8
    history = state.astype(float)
    rated = [1, 2, 3]
    peak = [3, 5, 4]
    gain = [0.25, 0.5, 1]
    constants = [0.3, 0.75, 1.25]
    worst = near = 0
    for index in range(24):
        dt = generator.integers(1, 9, nenv).astype(dtype) / 16
        command = generator.uniform(-8, 8, state.shape).astype(dtype)
        if index % 4 == 2:
            command *= 0.1
        result = step(state, command, dt=dt, rated_current=rated, peak_current=peak, capacity=10,
                      recovery=gain, torque_constant=constants)
        bounds, currents, torques = [np.empty_like(history) for _ in range(3)]
        clipped = np.empty(state.shape, bool)
        for row, motor in np.ndindex(state.shape):
            seconds = float(dt[row])
            reserve = history[row, motor]
            nominal = rated[motor]
            demand = float(command[row, motor])
            bound = min(peak[motor], math.hypot(nominal, math.sqrt(reserve / seconds)))
            near += abs(abs(demand) - bound) < 16 * np.finfo(dtype).eps * (bound + 1)
            applied = min(abs(demand), peak[motor])
            integral = seconds * (applied - nominal) * (applied + nominal)
            if integral > reserve:
                applied = bound
                reserve = 0
            else:
                reserve -= integral * (gain[motor] if integral < 0 else 1)
            history[row, motor] = min(10, reserve)
            bounds[row, motor] = bound
            currents[row, motor] = math.copysign(applied, demand)
            torques[row, motor] = currents[row, motor] * constants[motor]
            clipped[row, motor] = abs(demand) > bound
        worst = max(worst, check(result, (bounds, currents, torques, history, clipped), dtype))
        state = result.budget
    assert near <= 0.01 * state.size * 24


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [dict(dt=-1), dict(dt=np.nan), dict(dt=[1, 2]), dict(recovery=-1),
                                     dict(peak_current=1), dict(rated_current=-1), dict(capacity=-1),
                                     dict(torque_constant=np.inf), dict(enabled=1), dict(reset=0)])
def test_invalid_parameters(dtype, options):
    with pytest.raises(ValueError):
        step(np.zeros((1, 2), dtype), [[0, 1]], **options)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('balance, command', [(-1, 0), (17, 0), (np.nan, 0), (1, np.inf)])
def test_invalid_state(dtype, balance, command):
    with pytest.raises(ValueError):
        step(np.array([[balance]], dtype), [[command]])


TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    batches = count()
    if request.param == "trn2":
        compiler = compiled.fresh()

    def run(kernel, data):
        simulate = kernel.simulate_batch

        def launch(*inputs):
            if request.param == "nki":
                outputs = simulate(*inputs)
            else:
                folder = tmp_path / str(next(batches))
                folder.mkdir()
                neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert np.isin(outputs[-1], [0., 1.]).all()
            return outputs

        witness = _testing.simulator_only() if request.param == "nki" else nullcontext()
        with witness, patch.object(kernel, "simulate_batch", launch):
            return kernel.simulate(data)

    return run


def _check(result, expected, data, step):
    active = data.selected & data.enabled
    advance = active & ~data.reset
    distance = abs(abs(data.requested_current) - expected.current_limit)
    near = advance & (distance < TOL * (abs(expected.current_limit) + 1))
    assert near.sum() <= near.size * 0.01
    assert result.limited.dtype == np.bool_
    np.testing.assert_array_equal(result.limited[~near], expected.limited[~near])
    for name in expected._fields[:-1]:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        exact = ~advance | ~np.isfinite(reference)
        scale = abs(reference.astype(float)) + 1
        if name == "budget":
            exact |= (data.dt == 0) | (reference == 0) | (reference == data.capacity)
            excess = expected.current**2 - data.rated_current**2
            change = data.dt * np.where(excess < 0, data.recovery * excess, excess)
            scale = step * (abs(data.budget.astype(float)) + abs(change) + 1)
        elif name == "current_limit":
            exact |= reference == data.peak_current
        np.testing.assert_array_equal(actual[exact].view(np.uint32), reference[exact].view(np.uint32))
        error = abs(actual[~exact].astype(float) - reference[~exact])
        ratio = np.max(error / (TOL * scale[~exact]), initial=0.)
        assert ratio <= 1, name


def _trajectory(execute, initial, frames):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_overload_budget import kernel as drive

    kernel = drive.build(initial.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    state = initial.copy()
    reference = initial.copy()
    for step, (command, options) in enumerate(frames, 1):
        request = np.broadcast_to(np.asarray(command, np.float32), initial.shape)
        params = PARAMS | options
        expected = numpy_ref.run(reference, request, **params)
        result = execute(kernel, drive.bind(state, request, **params))
        _check(result, expected, drive.bind(reference, request, **params), step)
        state, reference = result.budget, expected.budget
    return result


def test_peak_feedback(execute):
    result = _trajectory(execute, np.full((1, 2), 16, np.float32), [([100, -50], {}), ([-20, 80], {})])
    np.testing.assert_array_equal(result.budget, [[4, 4]])


def test_deplete_recover_reuse(execute):
    frames = [([3, -3], {})] * 3 + [([0, -1], {})] * 2 + [([-8, 8], {})]
    result = _trajectory(execute, np.full((1, 2), 3, np.float32), frames)
    np.testing.assert_array_equal(result.budget, 0)


def test_dynamic_controls(execute):
    rows = np.arange(7)
    frames = [([-7, 1, 8], dict(dt=(rows + offset) / 8, reset=rows % 3 == offset,
                                selected=rows != offset, enabled=[True, False, True])) for offset in (0, 1)]
    _trajectory(execute, np.full((7, 3), 5, np.float32), frames)


def test_zero_capacity_and_time(execute):
    options = dict(capacity=0, dt=[0, 1], rated_current=[0, 2, 2], peak_current=[3, 4, 2])
    _trajectory(execute, np.zeros((2, 3), np.float32), [([9, -9, 1], options)])


def test_kernel_bypass_and_reset(execute):
    state = np.full((7, 3), 12, np.float32)
    state[0, 0] = np.nan
    options = dict(selected=np.arange(7) != 1, enabled=[True, False, True], reset=np.arange(7) < 3)
    command = np.tile([-10., 50., 1.], (7, 1))
    command[0, 0] = np.nan
    _trajectory(execute, state, [(command, options)])


def test_tail_and_per_drive_parameters(execute):
    rng = np.random.default_rng(164)
    shape = (129, 5)
    state = rng.uniform(0, 16, shape).astype(np.float32)
    request = rng.uniform(-10, 10, shape).astype(np.float32)
    options = dict(dt=rng.uniform(0.01, 2, 129), rated_current=[0, 1, 2, 3, 4], peak_current=[2, 3, 4, 5, 6],
                   torque_constant=rng.uniform(0, 1, shape), recovery=[0, 0.25, 0.5, 1, 2])
    state[-1, 0], request[-1, 0] = 16, -2
    result = _trajectory(execute, state, [(request, options)])
    assert not result.limited[-1, 0]
