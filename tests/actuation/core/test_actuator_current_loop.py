"""Independent feedback streams through real NKI and compiled trn2 launches, and independent scalar winding
solutions and sampled controller trajectories for the reference.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.core.actuator_current_loop import reference as numpy_ref
from neuron_sim.actuation.core.actuator_current_loop import reference as actuator_current_loop
from tests.support import compiled

BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launches(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv

    calls = []
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, *args):
        assert kernel.segment == 'actuator_current_loop'
        assert kernel.instructions['Vector'] > 0 and kernel.instructions['DMA'] == 23
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert len(args) == 16 and args[-1].dtype == np.int32
        if request.param == 'trn2':
            directory = tmp_path / str(len(calls))
            directory.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            outputs = simulate(kernel, *args)
        assert outputs[2].dtype == np.int32
        assert ((outputs[2] == 0) | (outputs[2] == 1)).all()
        calls.append(kernel.segment)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return calls


def _inputs(count, motors, axes):
    rng = np.random.default_rng(129)
    shape = count, motors

    def sample(size):
        return rng.uniform(-1, 1, size).astype(np.float32)

    def vector(values):
        return np.array(values[:motors], np.float32)

    return dict(actuator_moment=sample((*shape, axes)), qvel=sample((count, axes)), target_current=3 * sample(shape),
                current=sample(shape), integral=sample(shape), timestep=0.0625, resistance=vector([1, 2, 1.5]),
                inductance=vector([0.25, 0, 0.0625]), torque_constant=vector([0.5, 1, -0.25]),
                voltage_limit=vector([3, 4, 2]), current_limit=vector([2, 1, 3]), bus_voltage=5,
                kp=vector([1, 0.5, 2]), ki=vector([2, 0, 1]), backcalc=vector([4, 1, 2]), enabled=True)


def _frames(case, data):
    target = data['target_current']
    if case == 'reversal':
        data['actuator_moment'].fill(2)
        data['qvel'].fill(0)
        data['current'].fill(0.5)
        data['integral'].fill(0.25)
        data.update(timestep=0.125, bus_voltage=1)
        return [dict(target_current=np.full_like(target, value)) for value in [10] * 8 + [-2] * 2]
    if case == 'bus':
        data['qvel'].fill(0)
        data['current'].fill(0)
        data['integral'].fill(0)
        target.fill(2)
        return [dict(bus_voltage=bus) for bus in (5, 0.5, 0, 5)]
    if case == 'restart':
        return [dict(enabled=flag) for flag in (True, False, False, True)]
    if case == 'invalid':
        mask = np.indices(target.shape).sum(axis=0) % 3 != 0
        data['actuator_moment'][~mask] = np.nan
        target[~mask] = np.nan
        data['integral'][~mask] = np.nan
        data['current'][~mask] = np.nan
        return [dict(enabled=mask)]
    if case == 'tail':
        rng = np.random.default_rng(912)
        return [dict(bus_voltage=rng.uniform(0.2, 4, (len(target), 1)).astype(np.float32),
                     enabled=rng.random(target.shape) > 0.2) for step in range(2)]
    if case == 'instant':
        data['inductance'].fill(0)
        target[:] = [20, -20, 20]
        data['current_limit'].fill(0.25)
    if case == 'no_bias':
        data.update(ki=0)
        data['integral'].fill(100)
    if case == 'tiny':
        data.update(timestep=1e-4)
        data['resistance'].fill(1e-4)
    if case == 'zero_dt':
        data.update(timestep=0)
    if case == 'motor_limit':
        target[:] = [-10, 20, -10]
        data.update(bus_voltage=10, backcalc=3)
    return [{}]


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count', 'motors', 'axes', 'group'), [
    ('reversal', 1, 1, 1, 1), ('bus', 1, 1, 1, 1), ('restart', 7, 3, 2, 1), ('invalid', 11, 3, 2, 1),
    ('tail', 129, 3, 2, 1), ('instant', 5, 3, 4, 1), ('no_bias', 7, 3, 2, 2), ('tiny', 9, 1, 2, 1),
    ('zero_dt', 13, 3, 3, 1), ('motor_limit', 129, 3, 2, 2),
])
def test_feedback(launches, case, count, motors, axes, group):
    from neuron_sim.actuation.core.actuator_current_loop import kernel as loop

    data = _inputs(count, motors, axes)
    frames = _frames(case, data)
    reference = data.copy()
    worst = thresholds = active = 0
    results = []
    for frame in frames:
        data.update(frame)
        reference.update(frame)
        expected = numpy_ref.run(**reference)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference call')):
            actual = loop.run(**data, G=group)
        results.append(actual)
        held = ~np.broadcast_to(data['enabled'], (count, motors))
        frozen = held | (np.asarray(data['ki']) == 0)
        limit = np.minimum(data['voltage_limit'], data['bus_voltage']).astype(float)
        near = np.abs(np.abs(expected.unlimited_voltage.astype(float)) - limit) < BOUND * (limit + 1)
        thresholds += np.count_nonzero(near & ~held)
        active += np.count_nonzero(~held)
        for name in expected._fields:
            got, want = getattr(actual, name), getattr(expected, name)
            assert got.shape == want.shape and got.dtype == want.dtype
            if name == 'saturated':
                np.testing.assert_array_equal(got, want)
                continue
            finite = np.isfinite(want)
            np.testing.assert_array_equal(got[~finite], want[~finite])
            scale = BOUND * (np.abs(want[finite].astype(float)) + 1)
            ratio = (np.abs(got[finite].astype(float) - want[finite]) / scale).max(initial=0.)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
        np.testing.assert_array_equal(actual.voltage[expected.saturated], expected.voltage[expected.saturated])
        np.testing.assert_array_equal(actual.current[held], data['current'][held])
        np.testing.assert_array_equal(actual.next_integral[frozen], data['integral'][frozen])
        np.testing.assert_array_equal(actual.actuator_force[held], 0)
        np.testing.assert_array_equal(actual.voltage[held], 0)
        np.testing.assert_array_equal(actual.unlimited_voltage[held], 0)
        if case == 'zero_dt':
            dynamic = data['inductance'] > 0
            np.testing.assert_array_equal(actual.current[:, dynamic], data['current'][:, dynamic])
            np.testing.assert_array_equal(actual.next_integral, data['integral'])
        at_limit = np.abs(expected.current) == data['current_limit']
        np.testing.assert_array_equal(actual.current[at_limit], expected.current[at_limit])
        data.update(current=actual.current, integral=actual.next_integral)
        reference.update(current=expected.current, integral=expected.next_integral)
    assert thresholds * 100 <= active
    assert len(launches) == len(frames) * ((count + 128 * group - 1) // (128 * group))
    if case == 'reversal':
        assert all(result.voltage.item() == 1 for result in results[:8])
        assert results[-1].actuator_force.item() < 0
    if case == 'bus':
        assert [result.saturated.item() for result in results] == [False, True, True, False]
    if case == 'restart':
        np.testing.assert_array_equal(results[2].qfrc_actuator, 0)
        assert np.any(results[-1].current != results[0].current)


def _single(dtype):
    return dict(actuator_moment=np.array([[[2]]], dtype), qvel=np.array([[0]], dtype),
                target_current=np.array([[3]], dtype), current=np.array([[0.5]], dtype),
                integral=np.array([[0.25]], dtype), timestep=0.125, resistance=np.array([1], dtype),
                inductance=np.array([0.25], dtype), torque_constant=np.array([0.5], dtype),
                voltage_limit=np.array([5], dtype), current_limit=np.array([4], dtype),
                bus_voltage=6, kp=1, ki=2, backcalc=4, enabled=True)


def _scalar(data, previous, bias):
    shape = previous.shape
    moment = data['actuator_moment'].astype(float)
    speed = data['qvel'].astype(float)
    force = np.zeros(shape)
    voltage = np.zeros(shape)
    requested = np.zeros(shape)
    updated = bias.copy()
    current = previous.copy()
    dt = float(data['timestep'])
    dtype = data['current'].dtype
    params = {name: np.broadcast_to(np.asarray(data[name], dtype), shape).astype(float)
              for name in ('kp', 'ki', 'backcalc', 'bus_voltage', 'enabled', 'target_current')}
    for env, motor in np.ndindex(shape):
        slot = env, motor
        if not params['enabled'][slot]:
            continue
        constant = float(data['torque_constant'][motor])
        emf = constant * math.fsum(moment[slot] * speed[env])
        error = params['target_current'][slot] - previous[slot]
        gain = params['ki'][slot]
        demand = params['kp'][slot] * error + emf + (bias[slot] if gain else 0)
        limit = min(float(data['voltage_limit'][motor]), params['bus_voltage'][slot])
        applied = max(-limit, min(limit, demand))
        requested[slot], voltage[slot] = demand, applied
        resistance = float(data['resistance'][motor])
        inductance = float(data['inductance'][motor])
        steady = (applied - emf) / resistance
        decay = math.exp(-dt * resistance / inductance) if inductance else 0
        amps = steady + (previous[slot] - steady) * decay
        cap = float(data['current_limit'][motor])
        current[slot] = max(-cap, min(cap, amps))
        force[slot] = constant * current[slot]
        if gain:
            updated[slot] += dt * gain * error - dt * params['backcalc'][slot] * (demand - applied)
    load = np.zeros_like(speed)
    for env, axis in np.ndindex(speed.shape):
        load[env, axis] = math.fsum(moment[env, :, axis] * force[env])
    return dict(unlimited_voltage=requested, voltage=voltage, current=current, next_integral=updated,
                actuator_force=force, qfrc_actuator=load)


def _trajectory(data, frames):
    dtype = data['current'].dtype
    previous, bias = data['current'].astype(float), data['integral'].astype(float)
    worst = 0
    thresholds = 0
    active_count = 0
    results = []
    for step, changes in enumerate(frames):
        data.update(changes)
        expected = _scalar(data, previous, bias)
        previous, bias = expected['current'], expected['next_integral']
        result = actuator_current_loop.run(**data)
        assert result.saturated.dtype == np.bool_
        np.testing.assert_array_equal(result.saturated, expected['voltage'] != expected['unlimited_voltage'])
        for name, reference in expected.items():
            actual = getattr(result, name)
            assert actual.dtype == dtype and actual.shape == reference.shape
            bound = 16 * float(np.finfo(dtype).eps) * (np.abs(reference) + 1)
            ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
            assert ratio <= 1, (step, name, ratio)
            worst = max(worst, ratio)
        held = ~np.broadcast_to(data['enabled'], previous.shape)
        limit = np.minimum(data['voltage_limit'], np.asarray(data['bus_voltage'], dtype)).astype(float)
        near = np.abs(np.abs(expected['unlimited_voltage']) - limit) < 16 * np.finfo(dtype).eps * (limit + 1)
        thresholds += np.count_nonzero(near & ~held)
        active_count += np.count_nonzero(~held)
        clipped = result.saturated
        np.testing.assert_array_equal(result.voltage[clipped], expected['voltage'][clipped])
        np.testing.assert_array_equal(result.current[held], data['current'][held])
        np.testing.assert_array_equal(result.actuator_force[held], 0)
        frozen = held | (np.asarray(data['ki']) == 0)
        np.testing.assert_array_equal(result.next_integral[frozen], data['integral'][frozen])
        data.update(current=result.current, integral=result.next_integral)
        results.append(result)
    assert thresholds * 100 <= active_count
    return results


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-4, 0, 4])
def test_bus_drop(dtype, speed):
    data = _single(dtype)
    data['qvel'].fill(speed)
    results = _trajectory(data, [dict(bus_voltage=bus) for bus in (8, 1, 0.5, 0, 2, 8)])
    np.testing.assert_array_equal(results[3].voltage, 0)
    if speed == 4:
        np.testing.assert_array_equal(results[0].voltage, 5)
        np.testing.assert_array_equal(results[1].voltage, 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_torque_after_reversal(dtype):
    data = _single(dtype)
    data.update(bus_voltage=1)
    data['target_current'].fill(10)
    for _ in range(8):
        result = actuator_current_loop.run(**data)
        np.testing.assert_array_equal(result.voltage, 1)
        data.update(current=result.current, integral=result.next_integral)
    data['target_current'].fill(-2)
    for _ in range(2):
        result = actuator_current_loop.run(**data)
        data.update(current=result.current, integral=result.next_integral)
    assert result.actuator_force.item() < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('ki', [0, 2])
def test_reversal(dtype, ki):
    data = _single(dtype)
    data.update(ki=ki, bus_voltage=1)
    frames = [dict(target_current=np.array([[target]], dtype)) for target in [10] * 8 + [-2] * 8]
    _trajectory(data, frames)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_resume(dtype):
    results = _trajectory(_single(dtype), [{}, dict(enabled=False), {}, dict(enabled=True)])
    np.testing.assert_array_equal(results[1].qfrc_actuator, 0)
    np.testing.assert_array_equal(results[2].voltage, 0)
    assert results[3].current.item() > results[0].current.item()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_gain_ignores_bias(dtype):
    data = _single(dtype)
    data.update(ki=0)
    data['integral'].fill(20)
    result, = _trajectory(data, [{}])
    np.testing.assert_array_equal(result.voltage, 2.5)
    np.testing.assert_array_equal(result.next_integral, 20)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_instant_current_limit(dtype, sign):
    data = _single(dtype)
    data['inductance'].fill(0)
    data['target_current'].fill(12 * sign)
    with np.errstate(all='raise'):
        result, = _trajectory(data, [{}])
    np.testing.assert_array_equal(result.current, 4 * sign)
    np.testing.assert_array_equal(result.actuator_force, 2 * sign)
    np.testing.assert_array_equal(result.qfrc_actuator, 4 * sign)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_history(dtype, nenv):
    rng = np.random.default_rng(29)
    shape = nenv, 3
    data = dict(actuator_moment=rng.uniform(-1, 1, (*shape, 2)).astype(dtype),
                qvel=rng.uniform(-2, 2, (nenv, 2)).astype(dtype),
                target_current=rng.uniform(-4, 4, shape).astype(dtype),
                current=rng.uniform(-1, 1, shape).astype(dtype), integral=rng.uniform(-1, 1, shape).astype(dtype),
                timestep=0.0625, resistance=np.array([1, 2, 1.5], dtype), inductance=np.array([0.25, 0, 0.5], dtype),
                torque_constant=np.array([0.5, 1, 0.25], dtype), voltage_limit=np.array([3, 4, 2], dtype),
                current_limit=np.array([2, 1, 3], dtype), kp=[1, 0.5, 2], ki=[2, 0, 1], backcalc=[4, 1, 2])
    frames = [dict(bus_voltage=rng.uniform(0.25, 5, (nenv, 1)).astype(dtype), enabled=rng.random(shape) > 0.2)
              for _ in range(6)]
    _trajectory(data, frames)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('name', 'value'), [('bus_voltage', -1), ('kp', np.inf), ('ki', -1),
                                             ('backcalc', np.nan), ('enabled', 1)])
def test_invalid_parameter(dtype, name, value):
    data = _single(dtype)
    data[name] = value
    with pytest.raises(ValueError):
        actuator_current_loop.run(**data)
