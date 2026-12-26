"""Check the ring against an unbounded log of absolute time intervals, and compare every standalone output with the
reference on both execution levels."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_power_window import reference as window
from neuron_sim.actuation.drives.drive_power_window import reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _step(dtype, state, dt, drive, regen=0, **kwargs):
    return window.run(np.ones((1, 2, 1), dtype), np.ones((1, 1), dtype), np.array([[drive, -regen]], dtype),
                      [[0, 1]], state, dt, 1, 4, **kwargs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first, second, expected', [(0.75, 0.25, 2), (0.25, 0.75, 4)])
def test_duration_not_sample_count(dtype, first, second, expected):
    state = window.empty_state(1, 1, 3, dtype)
    start = _step(dtype, state, first, 4)
    idle = _step(dtype, start.state, second, 0)
    assert idle.drive_energy.item() == first * 4
    result = _step(dtype, idle.state, 0.25, 12)
    assert result.available_energy.item() == expected
    assert result.power.drive_used.item() == min(12, expected / 0.25)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_partial_expiry_then_wrap(dtype):
    state = window.empty_state(1, 1, 3, dtype)
    state = _step(dtype, state, 1, 4, 8).state
    for remaining in (0.875, 0.75):
        result = _step(dtype, state, 0.125, 0, 2)
        state = result.state
        assert state.duration[0, 0, 0] == remaining
        assert result.drive_energy.item() == remaining * 4
        assert result.regen_energy.item() == remaining * 8 + (1 - remaining) * 2
    result = _step(dtype, state, 0.9375, 2)
    np.testing.assert_array_equal(result.state.duration, [[[0.9375, 0, 0.0625]]])
    assert result.regen_energy.item() == 0.125
    assert result.drive_energy.item() == 1.875


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dt', [0.5, 1, 2.5])
def test_actual_work_and_regen(dtype, dt):
    state = window.empty_state(1, 1, 2, dtype)
    result = _step(dtype, state, dt, 20, 30, regen_budget=3)
    span = min(dt, 1)
    assert result.drive_budget.item() == 4 / span
    assert result.drive_energy.item() == 4
    assert result.regen_energy.item() == 3 * span
    assert result.step_regen_energy.item() == 3 * dt
    np.testing.assert_array_equal(result.power.shaft_power, [[4 / span, -3]])
    follow = _step(dtype, result.state, 0.25, 10, 6)
    retained = min(span, 0.75)
    assert follow.available_energy.item() == 4 - retained * 4 / span
    assert follow.regen_energy.item() == retained * 3 + 1.5


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_full_ring_requires_expiration(dtype):
    state = window.empty_state(1, 1, 1, dtype)
    state = _step(dtype, state, 0.5, 6).state
    with pytest.raises(ValueError, match='capacity'):
        _step(dtype, state, 0.75, 8)
    assert _step(dtype, state, 1, 10).drive_energy.item() == 4
    assert _step(dtype, state, 0.25, 12, reset=True).drive_energy.item() == 3
    assert state.drive.item() == 6


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_budget_and_stationary(dtype):
    state = window.empty_state(1, 2, 2, dtype)
    result = window.run(np.array([[[1], [-1], [0], [2], [3]]], dtype), np.ones((1, 1), dtype),
                        np.full((1, 5), 5, dtype), [[0, 1, 2, 3], [-1] * 4], state, 0.5, 1, 0,
                        enabled=[True, True, True, False, True])
    np.testing.assert_array_equal(result.power.actuator_force, [[0, 5, 5, 0, 0]])
    np.testing.assert_array_equal(result.drive_energy, [[0, 0]])
    np.testing.assert_array_equal(result.regen_energy, [[2.5, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_interval_intersections(dtype, nenv):
    capacity = 5
    state = window.empty_state(nenv, 2, capacity, dtype)
    slots = [[2, 0, 1], [3, 4, -1]]
    moment = np.broadcast_to(np.array([[1, 0], [0, -1], [0, 1], [-1, 0], [1, 0]], dtype), (nenv, 5, 2))
    qvel = np.broadcast_to(np.array([2, 1], dtype), (nenv, 2))
    speed = np.array([2, -1, 1, -2, 2])
    envs, groups = np.indices((nenv, 2))
    widths = np.array([1, 1.125], dtype)
    times = np.zeros((nenv, 2))
    logs = {(env, group): [] for env, group in np.ndindex(times.shape)}
    rng = np.random.default_rng(71)
    worst = 0.0
    eps = 16 * np.finfo(dtype).eps
    near = 0

    def check(actual, expected, scale=None):
        nonlocal worst
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = eps * (1 + (np.abs(expected) if scale is None else scale))
        ratio = np.abs(actual.astype(float) - expected) / bound
        assert np.all(ratio <= 1), (step, ratio.max())
        worst = max(worst, ratio.max())

    for step in range(18):
        dt = np.array([0.25, 0.375, 0.5, 0.75, 1.25], dtype)[(envs + groups + step) % 5]
        reset = (envs + groups * 9 + step) % 17 == 6
        limit = (1.75 + (envs + step + groups) % 4 * 0.5).astype(dtype)
        request = rng.uniform(0.4, 3.2, (nenv, 5)).astype(dtype)
        before = [field.copy() for field in state]
        result = window.run(moment, qvel, request, slots, state, dt, widths, limit, regen_budget=1.875, reset=reset)
        for field, original in zip(state, before, strict=True):
            np.testing.assert_array_equal(field, original)
        state = result.state
        force = request.astype(float)
        limited = np.zeros_like(force, bool)
        available, budget, drive, regen, work, returned = np.zeros((6, nenv, 2))
        duration, history, feedback = np.zeros((3, nenv, 2, capacity))
        cursor = np.zeros_like(envs)
        for key, log in logs.items():
            env, group = key
            if reset[key]:
                log.clear()
            start = times[key]
            end = start + float(dt[key])
            times[key] = end
            left = end - float(widths[group])
            prior = sum(max(0, stop - max(begin, left)) * used for begin, stop, used, _ in log)
            available[key] = max(0, float(limit[key]) - prior)
            budget[key] = available[key] / (end - max(start, left))
            motors = [motor for motor in slots[group] if motor >= 0]
            for sign, cap, usage in ((1, budget[key], drive), (-1, 1.875, regen)):
                selected = [motor for motor in motors if speed[motor] * sign > 0]
                demand = sum(abs(speed[motor] * force[env, motor]) for motor in selected)
                near += int(abs(demand - cap) < eps * (cap + 1))
                for motor in selected:
                    if demand > cap:
                        limited[env, motor] = True
                        force[env, motor] = cap * force[env, motor] / demand
                    usage[key] += abs(speed[motor] * force[env, motor])
            log.append((start, end, drive[key], regen[key]))
            cursor[key] = len(log) % capacity
            for index, (begin, stop, used, recovered) in enumerate(log):
                overlap = min(end, stop) - max(left, begin)
                if overlap > 0:
                    slot = (*key, index % capacity)
                    duration[slot], history[slot], feedback[slot] = overlap, used, recovered
                    work[key] += overlap * used
                    returned[key] += overlap * recovered
        np.testing.assert_array_equal(state.cursor, cursor)
        np.testing.assert_array_equal(state.duration, duration)
        np.testing.assert_array_equal(result.power.limited, limited)
        np.testing.assert_array_equal(result.power.drive_limited, limited[:, [0, 4]])
        np.testing.assert_array_equal(result.power.regen_limited, limited[:, [1, 3]])
        np.testing.assert_array_equal(result.power.actuator_velocity, np.broadcast_to(speed, force.shape))
        check(state.drive, history)
        check(state.regen, feedback)
        check(result.available_energy, available)
        check(result.drive_budget, budget)
        check(result.drive_energy, work)
        check(result.regen_energy, returned)
        check(result.step_regen_energy, regen * dt)
        check(result.power.drive_used, drive)
        check(result.power.regen_used, regen)
        check(result.power.actuator_force, force)
        check(result.power.shaft_power, force * speed)
        terms = moment * force[..., None]
        check(result.power.qfrc_actuator, terms.sum(axis=1), np.abs(terms).sum(axis=1))
    assert near <= 0.01 * 18 * nenv * 4


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv

    launches = []
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'trn2':
        compiler = compiled.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', with_stats)

    def launch(kernel, *args):
        launches.append(kernel.segment)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert stats['instructions'] == kernel.instructions
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return launches


def _compare(actual, expected, moment=None, field=''):
    if isinstance(expected, tuple):
        assert actual._fields == expected._fields
        if field == 'power':
            moment = np.abs(moment.astype(np.float64) * expected.actuator_force[..., None]).sum(axis=1)
        return max(_compare(left, right, moment, name)
                   for name, left, right in zip(expected._fields, actual, expected, strict=True))
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    if expected.dtype != np.float32:
        np.testing.assert_array_equal(actual, expected)
        return 0.
    load = field == 'qfrc_actuator'
    exact = ((moment == 0) if load else (expected == 0)) | ~np.isfinite(expected)
    np.testing.assert_array_equal(actual[exact], expected[exact])
    target = expected[~exact].astype(np.float64)
    magnitude = moment[~exact] if load else abs(target)
    ratio = abs(actual[~exact] - target) / (16 * np.finfo(np.float32).eps * (magnitude + 1))
    assert np.all(ratio <= 1), (actual, expected, ratio)
    return ratio.max(initial=0.)


def _check(level, *args, **kwargs):
    from neuron_sim.actuation.drives.drive_power_window import kernel as device

    before = len(level)
    expected = reference.run(*args, **kwargs)
    request = expected.power.actuator_velocity * args[2]
    regen = np.broadcast_to(kwargs.get('regen_budget', np.inf), expected.drive_budget.shape)
    near = 0
    for group, row in enumerate(args[3]):
        members = [index for index in row if index >= 0]
        for sign, caps in ((1, expected.drive_budget), (-1, regen)):
            total = np.maximum(sign * request[:, members], 0).sum(axis=1)
            cap = caps[:, group]
            near += np.count_nonzero(abs(total - cap) < 16 * np.finfo(np.float32).eps * (cap + 1))
    points = sum(value.size for value in (*expected.state, *expected.power, expected.available_energy,
                                          expected.drive_budget, *expected[4:]))
    assert near * 100 <= points
    actual = device.run(*args, **kwargs)
    assert level[before:] == ['drive_power_window'] * ((len(args[0]) + 127) // 128)
    _compare(actual, expected, args[0])
    return actual


@pytest.mark.parametrize('dt,cursor,limit', [
    pytest.param(.25, 2, 5., id='partial-once'),
    pytest.param(.5, 0, 1., id='wrapped-exhausted'),
    pytest.param(1.5, 1, 3., id='long-step-regen'),
    pytest.param(.125, 2, np.inf, id='unlimited'),
])
def test_history(level, dt, cursor, limit):
    state = reference.empty_state(1, 1, 3, np.float32)
    state.cursor[:] = cursor
    state.duration[0, 0, cursor - 1] = .25
    state.duration[0, 0, cursor - 2] = .75
    state.drive[0, 0, cursor - 1] = 4
    state.drive[0, 0, cursor - 2] = 2
    state.regen[0, 0, cursor - 2] = 8
    result = _check(level, np.ones((1, 3, 1), 'f'), np.ones((1, 1), 'f'), np.array([[10, 5, -8]], 'f'),
                    [[0, 1, 2]], state, dt, 1, limit, regen_budget=3)
    if dt == .25:
        assert result.available_energy.item() == 3
        _compare(result.drive_energy, np.array([[5]], 'f'))
    _compare(result.step_regen_energy, np.array([[3 * dt]], 'f'))
    assert state.cursor.item() == cursor


@pytest.mark.parametrize('nenv', [7, 129])
def test_group_clocks_and_members(level, nenv):
    env = np.arange(nenv)[:, None]
    state = reference.empty_state(nenv, 2, 3, np.float32)
    state.cursor[:] = (env + [0, 1]) % 3
    for age in (1, 2):
        index = env, np.arange(2), (state.cursor - age) % 3
        state.duration[index] = .25 * age
        state.drive[index] = age + 1
        state.regen[index] = age * .5
    moment = np.broadcast_to(np.array([[1, 0], [0, 1], [1, 1], [1, -1], [0, 0], [2, 2]], 'f'), (nenv, 6, 2))
    qvel = np.column_stack((1 + env % 5, 2 + env % 3)).astype('f')
    force = np.broadcast_to(np.array([8, 4, -3, 2, 6, 10], 'f'), (nenv, 6))
    dt = .125 * (1 + (env + [1, 3]) % 10)
    enabled = (env + np.arange(6)) % 4 != 1
    reset = (env + [0, 2]) % 5 == 2
    _check(level, moment, qvel, force, [[1, 0, 2], [4, -1, 3]], state, dt, [1, .75], [2.375, 1.625],
           regen_budget=[3.25, 1.75], enabled=enabled, reset=reset)


@pytest.mark.simulator
def test_capacity_and_reset():
    from neuron_sim.actuation.drives.drive_power_window import kernel as device

    state = reference.empty_state(1, 1, 1, np.float32)
    state.duration[:] = .5
    args = np.ones((1, 1, 1), 'f'), np.ones((1, 1), 'f'), np.ones((1, 1), 'f'), [[0]], state, .25, 1, 2
    with pytest.raises(ValueError, match='capacity'):
        device.run(*args)
    _compare(device.run(*args, reset=True), reference.run(*args, reset=True), args[0])


@pytest.mark.simulator
def test_feedback_across_wrap():
    from neuron_sim.actuation.drives.drive_power_window import kernel as device

    actual = expected = reference.empty_state(1, 1, 3, np.float32)
    moment = np.ones((1, 2, 1), 'f')
    for dt, request in ((1., 8), (.125, 0), (.125, 0), (.9375, 2), (.25, 10)):
        args = moment, np.ones((1, 1), 'f'), np.array([[request, -2]], 'f'), [[0, 1]]
        observed = device.run(*args, actual, dt, 1, 4)
        target = reference.run(*args, expected, dt, 1, 4)
        _compare(observed, target, moment)
        actual, expected = observed.state, target.state


@pytest.mark.simulator
def test_empty_batch():
    from neuron_sim.actuation.drives.drive_power_window import kernel as device

    args = (np.empty((0, 2, 1), 'f'), np.empty((0, 1), 'f'), np.empty((0, 2), 'f'), [[0, 1]],
            reference.empty_state(0, 1, 3, np.float32), .25, 1, 4)
    _compare(device.run(*args), reference.run(*args), args[0])
