"""Independent chronological and end-state equations for delayed feedback.

Run the same raw histories and runtime perturbations through both NKI levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_measurement_delay import reference as pd
from neuron_sim.actuation.pd.pd_measurement_delay import reference as numpy_ref

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _empty(dtype, nenv=1, nv=1, capacity=4):
    return pd.History(np.zeros((nenv, capacity, 1 + 2 * nv), dtype), np.zeros(nenv, int), np.zeros(nenv, int))


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    ratio = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (np.abs(expected) + 1))
    assert np.max(ratio) <= 1, ratio.max()
    return ratio.max()


def _scalar(dtype, history, time, qpos, qvel, delay, **options):
    return pd.step(np.array([[[2]]], dtype), qpos, qvel, 1, -0.5, 4, 2, 0.5, 0.25,
                   time, delay, history, **options)


@pytest.mark.parametrize('speed,acceleration,delay', [(0, 0, 0.5), (2, 0, 0.5), (1, 2, 0.5), (1, 2, 0)])
def test_motion(dtype, speed, acceleration, delay):
    history = _empty(dtype)
    for time in (0, 0.25, 0.875, 1):
        position = speed * time + acceleration * time**2 / 2
        velocity = speed + acceleration * time
        result = _scalar(dtype, history, time, position, velocity, delay)
        history = result.history
    stamp = 0.25 if delay else 1
    assert result.index.item() == (1 if delay else 3)
    assert result.measurement_time.item() == stamp
    measured = speed * stamp + acceleration * stamp**2 / 2
    rate = speed + acceleration * stamp
    predicted = measured + (1 - stamp) * rate
    assert result.feedback_qpos.item() == predicted
    assert result.feedback_qvel.item() == rate
    end_speed = (2 * rate + 0.25 * (4 * (1 - predicted) - 1 + 0.5)) / (2 + 0.25 * (2 + 4 * 0.25))
    _check(result.actuator_force, 4 * (1 - predicted - 0.25 * end_speed) + 2 * (-0.5 - end_speed), dtype)
    _check(result.qvel, velocity + end_speed - rate, dtype)


@pytest.mark.parametrize('delay,max_age,index,stale', [(1, 1, 0, False), (0.5, 0.75, 0, True), (2, 3, -1, False)])
def test_age_boundary(dtype, delay, max_age, index, stale):
    first = _scalar(dtype, _empty(dtype), 0, 3, -2, 0)
    result = _scalar(dtype, first.history, 1, 9, 4, delay, max_age=max_age, active=np.array([False]), force_min=1)
    assert result.index.item() == index
    assert result.stale.item() == stale
    assert result.valid.item() == (index >= 0 and not stale)
    assert result.measured_qvel.item() == (-2 if index >= 0 else 0)
    if result.valid.item():
        assert result.actuator_force.item() >= 1
    else:
        assert result.actuator_force.item() == result.unlimited_force.item() == 0
        assert result.feedback_qpos.item() == result.feedback_qvel.item() == 0
        _check(result.qvel, 4.0625, dtype)


def test_restart_clock_before_overwrite(dtype):
    first = _scalar(dtype, _empty(dtype, capacity=1), 2, 1, 3, 0)
    with pytest.raises(ValueError, match='increasing'):
        _scalar(dtype, first.history, 1, 2, 4, 0)
    reset = _scalar(dtype, first.history, 0, 2, 4, 0, reset_ids=[0])
    assert reset.valid.item() and reset.measured_qvel.item() == 4
    assert reset.measurement_time.item() == 0


def _dense(matrix, position, velocity, enabled, dt):
    identity = np.eye(2)
    zero = np.zeros_like(identity)
    stiffness = np.diag(enabled * [4, 3])
    damping = np.diag(enabled * [1, 2])
    external = np.array([0.25, -0.5])
    system = np.block([[identity, -dt * identity, zero],
                       [zero, matrix, -dt * identity],
                       [stiffness, damping, identity]])
    rhs = np.concatenate((position, matrix @ velocity + dt * external,
                          stiffness @ [1, -1] + damping @ [-0.5, 0.25]))
    unlimited = np.linalg.solve(system, rhs)[-2:]
    force = np.where(enabled, np.clip(unlimited, [-1, -2], [0.75, 1]), 0)
    return unlimited, force, np.linalg.solve(matrix, dt * (force + external))


@pytest.mark.parametrize('nenv,capacity', [(1, 1), (7, 3), (129, 5)])
def test_async_history_and_coupling(dtype, nenv, capacity):
    rows = np.arange(nenv)
    matrix = np.tile(np.array([[2, 0.5], [0.5, 1.5]], dtype), (nenv, 1, 1))
    matrix[:, 0, 0] += (rows % 4) / 8
    dt = np.asarray((1 + rows % 3) / 32, dtype)
    delay = np.column_stack((rows % 4, (rows + 2) % 5)).astype(dtype) / 8
    enabled = np.column_stack((rows % 5 != 4, rows % 6 != 3))
    history = _empty(dtype, nenv, 2, capacity)
    records = [[] for _ in rows]
    worst = 0
    thresholds = 0
    for tick in range(13):
        time = np.asarray((tick * 2 + tick // 3 + rows % 2) / 16, dtype)
        qpos = np.column_stack((rows % 9 / 4 - time, time**2 - rows % 7 / 4)).astype(dtype)
        qvel = np.column_stack((0.5 - time, 2 * time)).astype(dtype)
        active = (rows + tick) % 5 != 2
        reset = rows[(rows % 3 == 1) & (tick == 6)]
        before = tuple(field.copy() for field in history)
        result = pd.step(matrix, qpos, qvel, [1, -1], [-0.5, 0.25], [4, 3], [1, 2], [0.25, -0.5], dt,
                         time, delay, history, max_age=0.375, active=active, reset_ids=reset,
                         force_min=[-1, -2], force_max=[0.75, 1], enabled=enabled)
        for field, old in zip(history, before, strict=True):
            np.testing.assert_array_equal(field, old)
        history = result.history
        index = np.full((nenv, 2), -1)
        stamp, measured, rate, predicted = np.zeros((4, nenv, 2))
        stale = np.zeros_like(enabled)
        for row, log in enumerate(records):
            if row in reset:
                log.clear()
            if active[row]:
                log.append((time[row], qpos[row], qvel[row]))
            assert history.cursor[row] == len(log) % capacity
            assert history.length[row] == min(len(log), capacity)
            for axis in range(2):
                for number, (sample, position, velocity) in reversed(list(enumerate(log))[-capacity:]):
                    if sample <= time[row] - delay[row, axis]:
                        index[row, axis] = number % capacity
                        stamp[row, axis] = sample
                        measured[row, axis] = position[axis]
                        rate[row, axis] = velocity[axis]
                        age = float(time[row]) - float(sample)
                        stale[row, axis] = age > 0.375
                        if not stale[row, axis]:
                            predicted[row, axis] = position[axis] + age * float(velocity[axis])
                        break
        valid = (index >= 0) & ~stale
        feedback_rate = np.where(valid, rate, 0)
        for actual, expected in zip(result[1:9], (index, stamp, measured, rate, stale, valid, predicted, feedback_rate),
                                    strict=True):
            np.testing.assert_array_equal(actual, expected)
        drives = valid & enabled
        unlimited, force, delta = np.stack([
            _dense(matrix[row].astype(float), predicted[row], feedback_rate[row], drives[row], float(dt[row]))
            for row in rows], axis=1)
        for limit in (np.array([-1, -2]), np.array([0.75, 1])):
            thresholds += np.count_nonzero(np.abs(unlimited - limit) < 16 * np.finfo(dtype).eps * (abs(limit) + 1))
        fixed = ~drives | (unlimited <= [-1, -2]) | (unlimited >= [0.75, 1])
        np.testing.assert_array_equal(result.actuator_force[fixed], force[fixed])
        for actual, expected in zip(result[9:], (unlimited, force, delta, qvel + delta), strict=True):
            worst = max(worst, _check(actual, expected, dtype))
    assert thresholds == 0


def _inputs(nenv, nv, capacity):
    rows = np.arange(nenv)
    axes = np.arange(nv)
    phase = (rows[:, None] + axes) % 7
    inertia = np.full((nenv, nv, nv), 0.375, np.float32)
    inertia[:, axes, axes] = 1.5 + phase / 8
    cursor = (rows + 1) % capacity
    length = np.full(nenv, capacity, np.int32)
    ring = np.empty((nenv, capacity, 1 + 2 * nv), np.float32)
    time = (rows % 5 - 2).astype(np.float32) / 4
    for rank in range(capacity):
        slot = (cursor - 1 - rank) % capacity
        ring[rows, slot, 0] = time - (rank + 1) ** 2 / 8
        ring[rows, slot, 1:1 + nv] = (phase - 3) / 4 + rank
        ring[rows, slot, 1 + nv:] = (phase + 2) / 8 - rank
    return dict(inertia=inertia, qpos=phase / 4 + 1, qvel=phase / 8 - 2,
                target_qpos=1 - axes, target_qvel=axes / 2, kp=4 + axes, kd=1 + phase / 8,
                qfrc_applied=(phase - 2) / 4, timestep=(1 + rows % 3) / 32, time=time,
                delay=0.0625 + (phase % 2) / 4, history=numpy_ref.History(ring, cursor, length),
                active=np.zeros(nenv, bool))


def _case(name, nenv, nv, capacity):
    data = _inputs(nenv, nv, capacity)
    rows = np.arange(nenv)
    if name == 'sample':
        data.update(active=np.ones(nenv, bool), delay=0.)
    elif name == 'partial':
        data['history'].length[:] = rows % capacity
    elif name == 'stale':
        data.update(max_age=0.25, force_min=0.2)
    elif name == 'reset':
        data.update(active=rows % 2 == 0, reset_ids=rows[rows % 3 != 2], delay=[0, 0.25])
    elif name == 'limit':
        data.update(force_min=[-0.5, -1], force_max=[0.25, 0.75])
    elif name == 'disabled':
        data.update(enabled=[True, False], force_min=[-3., 1.])
    elif name == 'tail':
        data.update(active=rows % 4 != 2, reset_ids=[3, 63], max_age=0.75, force_min=-1., force_max=2.)
        data['time'][-1] += 0.375
    return data


def _compare(actual, expected, data):
    from neuron_sim.actuation.pd.pd_measurement_delay import kernel

    values = (*expected.history, *expected[1:])
    peak = absolute = 0.
    for name, ref in zip(kernel.BINDING.writes, values, strict=True):
        got = getattr(actual, name)
        assert got.shape == ref.shape
        if name not in ('unlimited_force', 'actuator_force', 'delta_qvel', 'next_qvel'):
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        assert got.dtype == ref.dtype == np.float32
        diff = abs(got.astype(np.float64) - ref)
        ratio = diff / (BOUND * (1 + abs(ref.astype(np.float64))))
        assert ratio.max() <= 1, (name, ratio.max())
        peak = max(peak, ratio.max())
        absolute = max(absolute, diff.max())
    disabled = ~(expected.valid & data.enabled)
    np.testing.assert_array_equal(actual.unlimited_force[disabled], 0.)
    fixed = disabled.copy()
    thresholds = 0
    for limit in (data.force_min, data.force_max):
        thresholds += np.count_nonzero(abs(expected.unlimited_force - limit) < BOUND * (1 + abs(limit)))
        fixed |= expected.actuator_force == limit
    np.testing.assert_array_equal(actual.actuator_force[fixed], expected.actuator_force[fixed])
    assert thresholds == 0


def _compiled(program, data, folder):
    from tests.support import compiled

    chunks = {name: [] for name in program.writes}
    for batch, args in enumerate(program.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        for name, output in zip(program.writes, outputs, strict=True):
            field = getattr(data, name)
            assert output.dtype == (np.float32 if field.dtype == np.float32 else np.int32)
            chunks[name].append(output.reshape(128, *field.shape[1:]))
    return data.replace(**{key: np.concatenate(parts)[:data.nenv] for key, parts in chunks.items()})


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv,nv,capacity', [
    ('sample', 1, 1, 1), ('paused', 1, 1, 3), ('partial', 7, 2, 3), ('stale', 7, 2, 3),
    ('reset', 7, 2, 3), ('limit', 7, 2, 3), ('disabled', 7, 2, 3), ('tail', 129, 2, 3),
    ('coupled', 7, 3, 4), ('delay', 7, 2, 3), ('identity', 7, 2, 3), ('response', 7, 2, 3),
])
def test_feedback(level, name, nenv, nv, capacity, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_measurement_delay import kernel

    program = kernel.build(nv=nv, capacity=capacity)

    def run(inputs, label):
        expected = numpy_ref.step(**inputs)
        data = kernel.bind(**inputs)
        if level == 'nki':
            with _testing.simulator_only():
                actual = program.simulate(data)
        else:
            actual = _compiled(program, data, tmp_path / label)
        _compare(actual, expected, data)
        return actual

    inputs = _case(name, nenv, nv, capacity)
    before = run(inputs, 'initial')
    if name == 'reset':
        history = kernel.History(before.next_ring, before.next_cursor, before.next_length)
        inputs.update(time=inputs['time'] + 0.5, history=history, reset_ids=(), active=np.ones(nenv, bool),
                      delay=0.5, max_age=0.5)
        after = run(inputs, 'resume')
        np.testing.assert_array_equal(after.valid[0], [True, True])
        np.testing.assert_array_equal(after.index[1], [-1, -1])
        return
    if name == 'delay':
        inputs['delay'][-1, 0] = 0.75
    elif name == 'identity':
        ring, cursor, _ = inputs['history']
        ring[-1, cursor[-1] - 1, 0] = inputs['time'][-1] - 0.03125
    elif name == 'response':
        inputs['inertia'][-1, 0, 1] = inputs['inertia'][-1, 1, 0] = -0.625
    else:
        return
    after = run(inputs, 'changed')
    for field in program.writes:
        np.testing.assert_array_equal(getattr(before, field)[:-1], getattr(after, field)[:-1])
    if name == 'response':
        np.testing.assert_array_equal(before.index, after.index)
    else:
        assert before.index[-1, 0] != after.index[-1, 0]
    assert np.all(before.delta_qvel[-1] != after.delta_qvel[-1])
