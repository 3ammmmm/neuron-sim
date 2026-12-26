"""Scalar closed-form checks of the scheduled current loop, and the same stateful traces in NKI and trn2
instruction simulation.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.current_gain_schedule import reference as schedule
from neuron_sim.actuation.drives.current_gain_schedule import reference as numpy_ref
from tests.support import compiled

BOUND = 16 * float(np.finfo(np.float32).eps)


def _reference_model(dtype):
    return dict(speed_grid=np.array([0, 3, 11], dtype), temperature_grid=np.array([-10, 15, 40, 90], dtype),
                kp_table=np.array([[1, 1.3, 1.4, 1.7], [1.2, 1.5, 1.9, 2], [1.6, 1.7, 2, 2.3]], dtype),
                ki_table=np.array([[4, 3, 2, 1], [5, 4, 2, 1.5], [8, 5, 4, 2]], dtype),
                resistance=np.array([2, 3, 2.5], dtype), inductance=np.array([0.25, 0, 0.5], dtype),
                torque_constant=np.array([0.125, 0.25, 0.0625], dtype), voltage_limit=np.array([2, 1.5, 3], dtype),
                timestep=0.03125)


def _scalar(model, drive, target, speed, temp, state):
    def gain(table):
        columns = [np.interp(abs(speed), model['speed_grid'], column) for column in model[table].T]
        return float(np.interp(temp, model['temperature_grid'], columns))

    kp, ki = gain('kp_table'), gain('ki_table')
    amps, bias, last = state
    error = target - amps
    demand = bias + (kp if last == -1 else last) * error
    limit = float(model['voltage_limit'][drive])
    applied = min(limit, max(-limit, demand))
    dt = model['timestep']
    bias = demand - kp * error
    if (demand - applied) * error <= 0:
        bias += error * ki * dt
    resistance, inductance, constant = (float(model[key][drive])
                                       for key in ('resistance', 'inductance', 'torque_constant'))
    steady = (applied - constant * speed) / resistance
    decay = math.exp(-dt * resistance / inductance) if inductance else 0
    amps = steady + (amps - steady) * decay
    return (kp, ki, demand, applied, amps, amps * constant), (amps, bias, kp), abs(demand) > limit


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_three_frames(dtype, nenv):
    model = _reference_model(dtype)
    shape = (nenv, 3)
    env, drive = np.indices(shape)
    reference = np.zeros((3, *shape))
    reference[2] = -1
    previous = None
    worst = near = 0
    eps = float(np.finfo(dtype).eps)
    for frame in range(3):
        phase = (env + drive + frame) % 3
        speed = np.choose(phase, [1.25, -7.5, 13]).astype(dtype)
        temp = np.choose(phase, [22, 67, -21]).astype(dtype) + (env % 7).astype(dtype)
        target = np.choose(phase, [0.75, -2.25, 0.375]).astype(dtype) + (env % 5).astype(dtype) / 32
        selected = (env[:, 0] + frame) % 11 != 7
        enabled = (env + drive + frame) % 5 != 4
        active = selected[:, None] & enabled
        target[~active] = np.nan
        expected = np.zeros((6, *shape))
        saturated = np.zeros(shape, bool)
        for row, axis in zip(*np.nonzero(active), strict=True):
            slot = (slice(None), row, axis)
            inputs = [float(field[row, axis]) for field in (target, speed, temp)]
            expected[slot], reference[slot], saturated[row, axis] = _scalar(
                model, axis, *inputs, reference[slot])
            limit = float(model['voltage_limit'][axis])
            near += int(abs(abs(expected[2, row, axis]) - limit) < 16 * eps * (limit + 1))

        result = schedule.run(target, speed, temp, previous, selected=selected, enabled=enabled, **model)
        for actual, truth in zip((*result[:6], *result.history), (*expected, *reference), strict=True):
            assert actual.shape == shape and actual.dtype == dtype
            ratio = np.max(np.abs(actual.astype(float) - truth) / (16 * eps * (np.abs(truth) + 1)))
            assert ratio <= 1, (frame, ratio)
            worst = max(worst, ratio)
        np.testing.assert_array_equal(result.saturated, saturated, strict=True)
        np.testing.assert_array_equal(result.disabled, selected[:, None] & ~enabled, strict=True)
        for field in result[:6]:
            assert field[~active].tobytes() == np.zeros_like(field[~active]).tobytes()
        assert not np.shares_memory(result.current, result.history.current)
        previous = result.history
    assert near == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('speed', 'temp', 'kp', 'ki'), [
    (0, -30, 1, 4), (-3, 40, 1.9, 2), (20, 120, 2.3, 2), (-11, 15, 1.7, 5), (3, 90, 2, 1.5)])
def test_knots(dtype, speed, temp, kp, ki):
    data = np.ones((1, 3), dtype)
    result = schedule.run(data / 4, data * speed, data * temp, None, **_reference_model(dtype))
    np.testing.assert_array_equal(result.kp, data * kp)
    np.testing.assert_array_equal(result.ki, data * ki)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_transfer(dtype):
    model = _reference_model(dtype)
    model.update(timestep=0, inductance=1, voltage_limit=10)
    data = np.ones((1, 3), dtype)
    first = schedule.run(data, data * 0, data * -10, None, **model)
    second = schedule.run(data, -data * 3, data * 90, first.history, **model)
    np.testing.assert_array_equal(second.kp, data * 2)
    np.testing.assert_array_equal(second.voltage, first.voltage)
    np.testing.assert_array_equal(second.history.bias, -data)
    third = schedule.run(data * 0, data * 3, data * 90, second.history, **model)
    np.testing.assert_array_equal(third.voltage, -data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_saturation_recovery(dtype):
    model = _reference_model(dtype)
    model.update(resistance=2, inductance=0, torque_constant=0.5, voltage_limit=1, timestep=0.125)
    data = np.ones((1, 3), dtype)
    previous = None
    for target, voltage, bias, clipped in [(4, 1, 0, True), (-4, -1, 0, True), (-0.25, 0.25, 0.125, False)]:
        result = schedule.run(data * target, data * 0, data * -10, previous, **model)
        np.testing.assert_array_equal(result.saturated, np.full(data.shape, clipped))
        assert not result.disabled.any()
        np.testing.assert_array_equal(result.voltage, data * voltage)
        np.testing.assert_array_equal(result.history.bias, data * bias)
        np.testing.assert_array_equal(result.history.current, data * voltage / 2)
        np.testing.assert_array_equal(result.actuator_force, data * voltage / 4)
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_limit_and_unwind(dtype):
    zero = np.zeros((129, 3), dtype)
    bias = zero + 5
    bias[-1, 0] = 3
    history = schedule.CurrentHistory(zero, bias, zero + 1)
    result = schedule.run(zero - 1, zero, zero - 10, history, **_reference_model(dtype))
    expected = np.ones_like(zero, bool)
    expected[-1, 0] = False
    np.testing.assert_array_equal(result.saturated, expected)
    np.testing.assert_array_equal(result.history.bias, bias - 0.125)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hold(dtype):
    data = np.array([[np.nan, -0., np.inf], [1, np.nan, -0.]], dtype)
    history = schedule.CurrentHistory(data.copy(), data.copy(), data.copy())
    result = schedule.run(data, data, data, history, selected=[False, True], enabled=[True, False, False],
                          **_reference_model(dtype))
    held = np.array([[True, True, True], [False, True, True]])
    for old, new in zip(history, result.history, strict=True):
        assert old.tobytes() == data.tobytes()
        assert new[held].tobytes() == data[held].tobytes()
        assert not np.shares_memory(old, new)
    np.testing.assert_array_equal(result.disabled, [[False] * 3, [False, True, True]])
    assert not result.saturated.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('key', 'value'), [
    ('speed_grid', [0, 1, 1]), ('temperature_grid', [-5, 0, 9, np.nan]), ('kp_table', np.ones((4, 3))),
    ('ki_table', -np.ones((3, 4))), ('voltage_limit', -1), ('resistance', 0), ('inductance', -1),
    ('timestep', -1), ('selected', 1), ('enabled', [1, 0, 1])])
def test_invalid(dtype, key, value):
    model = _reference_model(dtype)
    model[key] = value
    data = np.zeros((1, 3), dtype)
    with pytest.raises(ValueError):
        schedule.run(data, data, data, None, **model)


def _model():
    return dict(speed_grid=[0, 3, 11], temperature_grid=[-10, 15, 40, 90],
                kp_table=[[1, 1.3, 1.4, 1.7], [1.2, 1.5, 1.9, 2], [1.6, 1.7, 2, 2.3]],
                ki_table=[[4, 3, 2, 1], [5, 4, 2, 1.5], [8, 5, 4, 2]],
                resistance=[2, 3, 2.5], inductance=[0.25, 0, 0.5], torque_constant=[0.125, 0.25, 0.0625],
                voltage_limit=[2, 1.5, 3], timestep=0.03125)


def _trace(case, nenv, model):
    env, drive = np.indices((nenv, 3))
    zero = np.zeros(env.shape, np.float32)
    if case == 'recovery':
        model.update(resistance=2, inductance=0, torque_constant=0.5, voltage_limit=1, timestep=0.125)
        for target in (4, -4, -0.25):
            yield (zero + target, zero, zero - 10), True, True
    elif case == 'unwind':
        yield (zero - 1, zero, zero - 10), True, True
    elif case == 'inactive':
        enabled = (env + drive) % 3 != 1
        selected = env[:, 0] % 4 != 2
        data = np.where(selected[:, None] & enabled, zero + 0.75, np.nan)
        yield (data, -data, data * 56), selected, enabled
    elif case == 'knots':
        model.update(timestep=0, inductance=1)
        yield (zero + 0.25, zero + [0, -3, 11], zero + [-10, 40, 90]), True, True
    elif case == 'decay':
        model.update(speed_grid=[1, 6.5], temperature_grid=[5, 18, 55],
                     kp_table=[[0.5, 2, 1], [2, 1, 3]], ki_table=[[1, 3, 4], [5, 0.5, 1]],
                     resistance=[1, 2, 0.001], inductance=[0.03125, 0.001, 2])
        yield (zero + 0.3, zero + [-0.5, 3.25, -7], zero + env + 15), True, True
    else:
        for frame in range(3):
            phase = (env + drive + frame) % 3
            velocity = np.choose(phase, [1.25, -7.5, 13])
            heat = np.choose(phase, [22, 67, -21]) + env % 7
            target = np.choose(phase, [0.75, -2.25, 0.375]) + (env % 5) / 32
            yield (target, velocity, heat), (env[:, 0] + frame) % 11 != 7, (env + drive + frame) % 5 != 4


def _compare(actual, expected, previous, active, limit):
    from neuron_sim.actuation.drives.current_gain_schedule import kernel

    assert actual._fields == expected._fields and actual.history._fields == expected.history._fields
    worst = (0., 0., '', 0)
    for name, value, truth in zip(kernel.BINDING.writes, (*actual[:8], *actual.history),
                                  (*expected[:8], *expected.history), strict=True):
        assert value.shape == truth.shape and value.dtype == truth.dtype
        if truth.dtype == bool:
            np.testing.assert_array_equal(value, truth)
            continue
        held = truth
        if name.startswith('history_') and previous is not None:
            held = getattr(previous, name.removeprefix('history_'))
        assert value[~active].tobytes() == held[~active].tobytes(), name
        finite = np.isfinite(truth)
        np.testing.assert_array_equal(value[~finite], truth[~finite])
        difference = np.abs(np.subtract(value, truth, dtype=float, where=finite, out=np.zeros(value.shape)))
        ratio = difference / (BOUND * (np.abs(np.where(finite, truth, 0).astype(float)) + 1))
        index = np.unravel_index(np.argmax(ratio), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], truth[index], ratio[index])
        worst = max(worst, (float(ratio[index]), float(difference[index]), name, int(index[0])))
    distance = np.abs(np.abs(expected.requested_voltage) - limit)
    near = np.count_nonzero(active & (distance < BOUND * (limit + 1)))
    assert near <= active.size * 0.01
    return worst, near


def _check(case, nenv, tmp_path=None):
    from neuron_sim.actuation.drives.current_gain_schedule import kernel
    from tests.support.kernel_contract_checks import simulator_only

    model = _model()
    previous = reference = None
    zero = np.zeros((nenv, 3), np.float32)
    if case == 'unwind':
        bias = zero + 5
        bias[-1, 0] = 3
        previous = reference = numpy_ref.CurrentHistory(zero, bias, zero + 1)
    if case == 'inactive':
        old = zero + 0.5
        old[2] = [np.nan, np.inf, -0.]
        previous = reference = numpy_ref.CurrentHistory(old, -old, old)
    launches = 0
    if tmp_path is not None:
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(program, *args):
        nonlocal launches
        launches += 1
        if tmp_path is None:
            return simulate(program, *args)
        folder = tmp_path / str(launches)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    simulate = kernel.Kernel.simulate_batch
    worst = (0., 0., '', 0)
    near = 0
    for frame, (values, selected, enabled) in enumerate(_trace(case, nenv, model), 1):
        inputs = tuple(np.asarray(value, np.float32) for value in values)
        kwargs = dict(model, selected=selected, enabled=enabled)
        expected = numpy_ref.run(*inputs, reference, **kwargs)
        with patch.object(kernel.Kernel, 'simulate_batch', launch):
            if tmp_path is None:
                with simulator_only():
                    actual = kernel.run(*inputs, previous, **kwargs)
            else:
                actual = kernel.run(*inputs, previous, **kwargs)
        assert launches == frame * ((nenv + 127) // 128)
        if case == 'knots':
            np.testing.assert_array_equal(actual.kp, expected.kp, strict=True)
            np.testing.assert_array_equal(actual.ki, expected.ki, strict=True)
        active = np.broadcast_to(selected, (nenv,))[:, None] & np.broadcast_to(enabled, zero.shape)
        error, count = _compare(actual, expected, previous, active, np.asarray(model['voltage_limit'], np.float32))
        worst, near = max(worst, error), near + count
        previous, reference = actual.history, expected.history


CASES = [('crossing', 1), ('crossing', 7), ('crossing', 129), ('recovery', 7), ('unwind', 129),
         ('inactive', 7), ('knots', 1), ('decay', 7)]


@pytest.mark.simulator
@pytest.mark.parametrize('case, nenv', CASES)
def test_nki(case, nenv):
    _check(case, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('case, nenv', CASES)
def test_trn2(case, nenv, tmp_path):
    _check(case, nenv, tmp_path)
