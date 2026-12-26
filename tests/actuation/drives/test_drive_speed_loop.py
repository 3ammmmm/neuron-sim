"""Compare complete speed-loop histories on the two independent simulation paths.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_speed_loop import reference as numpy_ref
from neuron_sim.actuation.drives.drive_speed_loop import reference as loop


def _launch(kernel, compiler, folder, inputs, state):
    nenv, drives = inputs['target_velocity'].shape
    values = dict(inputs, **state._asdict())
    fields = {}
    for name in kernel.reads:
        if name in ('actuator_moment', 'qvel'):
            fields[name] = values[name]
        else:
            fields[name] = np.broadcast_to(values[name], (nenv, 1 if name == 'timestep' else drives))
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if compiler is None:
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
        for name, array in zip(kernel.writes, outputs, strict=True):
            assert array.dtype == (np.int32 if name in ('remaining', 'sampled') else np.float32)
        chunks.append([array.reshape(128 * kernel.G, -1) for array in outputs])
    return {name: np.concatenate(parts)[:nenv] for name, parts in zip(kernel.writes, zip(*chunks, strict=True),
                                                                     strict=True)}


def _check(actual, expected, previous, enabled):
    reference = {**expected.state._asdict(), **expected._asdict()}
    hold = enabled & ~expected.sampled
    peak = absolute = 0.
    for name, result in actual.items():
        target = reference[name]
        assert result.shape == target.shape
        if name in ('remaining', 'sampled'):
            np.testing.assert_array_equal(result, target)
            continue
        if name != 'qfrc_actuator':
            np.testing.assert_array_equal(result[~enabled], 0)
        if name in ('integral', 'unlimited_current', 'current_request'):
            np.testing.assert_array_equal(result[hold], getattr(previous, name)[hold])
        error = np.abs(result.astype(float) - target)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(target.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], target[worst], ratio.max())
        peak = max(peak, ratio.max())
        absolute = max(absolute, error.max())
    return peak, absolute


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,frames', [
    ('release', 1, 9), ('restart', 7, 4), ('phase', 7, 5), ('tail', 129, 3),
    ('limits', 7, 2), ('feedback', 1, 3), ('long_period', 1, 2),
])
def test_speed_loop(level, case, nenv, frames, tmp_path):
    from neuron_sim.actuation.drives.drive_speed_loop import kernel as loop

    compiler = None
    if level == 'trn2':
        from tests.support import compiled
        compiler = compiled.fresh()
    rows = np.arange(nenv)[:, None]
    mixed = case in ('phase', 'tail', 'restart')
    shape = (nenv, 3 if mixed else 1)
    moment = np.ones((*shape, 1), np.float32)
    model = dict(timestep=1., period=1, kp=1., ki=1., backcalc=1., integral_limit=16.,
                 speed_limit=8., resistance=1., inductance=0., torque_constant=1.,
                 voltage_limit=12., current_limit=1.)
    remaining = np.zeros(shape, np.int64)
    if mixed:
        moment = np.tile(np.array([[1, -.5], [-.25, -1], [.5, .25]], np.float32), (nenv, 1, 1))
        moment[:, 0, 0] += rows[:, 0] / 512
        period = 1 + (rows + np.arange(3)) % 5
        remaining = (2 * rows + np.arange(3)) % period
        model.update(timestep=1 / 32, period=period, kp=[.75, .5, 1], ki=[.5, 0, .75],
                     backcalc=[2, 1, 1.5], integral_limit=[.5, 1, .75], speed_limit=[3, 2, 4],
                     resistance=[1, 2, 1.5], inductance=[.125, 0, 2.5], torque_constant=[.5, 1, .75],
                     voltage_limit=[2, 3, 1.5], current_limit=[1.5, 2, 1])
    elif case == 'feedback':
        model.update(period=3, inductance=1, ki=.25, backcalc=.25, voltage_limit=2)
    elif case == 'long_period':
        model.update(period=2**25 + 3, timestep=2.**-26)
    kernel = loop.build(nu=shape[1], nv=moment.shape[2])
    history = np.zeros((4, *shape), np.float32)
    if mixed:
        history[:] = np.array([.25, -.75, -.5, .125])[:, None, None]
    state = reference = numpy_ref.State(remaining, *history)
    peak = absolute = 0.
    for frame in range(frames):
        enabled = np.ones(shape, bool)
        speed = np.zeros((nenv, moment.shape[2]), np.float32)
        target = np.full(shape, 4 if frame < 8 else -1.5, np.float32)
        if mixed:
            speed[:, 0] = (rows[:, 0] % 7 - 3) * .5 + frame * .25
            speed[:, 1] = (rows[:, 0] % 5 - 2) * .25 - frame * .5
            target[:] = (rows % 4 - 1) * .25 + np.array([1, -1, .5]) * (6 if frame < 2 else -1.5)
            if case == 'restart' and frame == 1:
                enabled[::2, :2] = False
        elif case == 'limits':
            speed[:, 0] = [4, -4, 9, -9, 2, -2, 5]
            target[:, 0] = [6, -6, 11, 0, 4, -4, 8]
            model['voltage_limit'] = 12 if not frame else 2.25
        elif case == 'feedback':
            speed[:] = 1.5 if frame else 0.
            target[:] = -8 if frame else 2.
        inputs = dict(model, actuator_moment=moment, qvel=speed, target_velocity=target, enabled=enabled)
        actual = _launch(kernel, compiler, tmp_path / str(frame), inputs, state)
        expected = numpy_ref.step(**inputs, state=reference)
        ratio, error = _check(actual, expected, state, enabled)
        peak, absolute = max(peak, ratio), max(absolute, error)
        if case == 'release':
            np.testing.assert_array_equal(actual['actuator_force'], 1 if frame < 8 else -.5)
        if case == 'limits':
            np.testing.assert_array_equal(actual['current_request'][:, 0],
                                          [.5, -.5, 0, 1, .75, -.75, .375] if not frame else
                                          [-1, 1, -1, 1, .25, -.25, -1])
        if case == 'restart' and frame == 2:
            np.testing.assert_array_equal(actual['sampled'][::2, :2], 1)
        if mixed:
            np.testing.assert_array_equal(actual['integral'][:, 1], state.integral[:, 1] * enabled[:, 1])
        reference = expected.state
        state = numpy_ref.State(actual['remaining'].astype(np.int64),
                                *(actual[name] for name in numpy_ref.State._fields[1:]))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _clamp(value, limit):
    return min(limit, max(-limit, value))


@pytest.mark.parametrize('nenv,ratio', [(1, 1), (7, 3), (129, 5)])
def test_series(dtype, nenv, ratio):
    rows = np.arange(nenv)[:, None]
    period = 1 + (rows + np.arange(3)) % ratio
    moment = np.tile(np.array([[1, -.5], [-.25, -1], [.5, .25]], dtype), (nenv, 1, 1))
    model = dict(kp=[.75, .5, 1], ki=[.5, 0, .75], backcalc=[2, 1, 1.5], integral_limit=[.5, 1, .75],
                 speed_limit=[3, 2, 4], resistance=[1, 2, 1.5], inductance=[.125, 0, .25],
                 torque_constant=[.5, 1, .75], voltage_limit=[2, 3, 1.5], current_limit=[1.5, 2, 1])
    dt = 1 / 32
    due = np.zeros_like(period)
    integral, raw, desired, current = np.zeros((4, nenv, 3))
    state = None
    peak = 0.
    for frame in range(32):
        speed = np.column_stack(((rows % 7 - 3) * .5 + (frame % 9 - 4) * .25,
                                 (rows % 5 - 2) * .25 + (frame % 7 - 3) * .5)).astype(dtype)
        target = ((rows % 4 - 1) * .25 + np.array([1, -1, .5]) * (6 if frame < 13 else -1.5)).astype(dtype)
        enabled = ((frame != 9) | (rows % 3 != 0)) & ((frame != 18) | (np.arange(3) != 1))
        result = loop.step(moment, speed, target, dt, period=period, state=state, enabled=enabled, **model)
        sampled = enabled & (due == frame)
        velocity, voltage, torque = np.zeros((3, nenv, 3))
        load = np.zeros((nenv, 2))
        for env, axis in np.ndindex(period.shape):
            slot = env, axis
            if not enabled[slot]:
                due[slot] = frame + 1
                integral[slot] = raw[slot] = desired[slot] = current[slot] = 0
                continue
            (kp, ki, gain, bound, cutoff, resistance, inductance, constant, supply, rated) = (
                values[axis] for values in model.values())
            arm = moment[slot].astype(float)
            omega = math.fsum(arm * speed[env])
            velocity[slot] = omega
            emf = constant * omega
            if sampled[slot]:
                due[slot] += period[slot]
                error = float(target[slot]) - omega
                raw[slot] = kp * error + integral[slot]
                cap = rated
                if (omega > 0 and raw[slot] > 0) or (omega < 0 and raw[slot] < 0):
                    cap *= max(0, cutoff - abs(omega)) / cutoff
                volts = _clamp(emf + resistance * _clamp(raw[slot], cap), supply)
                desired[slot] = _clamp((volts - emf) / resistance, rated)
            voltage[slot] = _clamp(emf + resistance * desired[slot], supply)
            steady = (voltage[slot] - emf) / resistance
            decay = math.exp(-dt * resistance / inductance) if inductance else 0.
            current[slot] = _clamp(steady + (current[slot] - steady) * decay, rated)
            torque[slot] = current[slot] * constant
            load[env] += arm * torque[slot]
            if sampled[slot] and ki:
                duration = (due[slot] - frame) * dt
                correction = gain * (current[slot] - raw[slot])
                integral[slot] = _clamp(integral[slot] + duration * (ki * error + correction), bound)

        assert result.sampled.dtype == np.bool_ and result.state.remaining.dtype == np.int64
        np.testing.assert_array_equal(result.sampled, sampled)
        np.testing.assert_array_equal(result.state.remaining, due - frame - 1)
        if state is not None:
            hold = enabled & ~sampled
            for old, new in zip(state[1:4], result.state[1:4], strict=True):
                np.testing.assert_array_equal(new[hold], old[hold])
        state = result.state
        expected = integral, raw, desired, current, velocity, voltage, torque, load
        for actual, reference in zip((*state[1:], *result[2:]), expected, strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
            relative = np.abs(actual - reference) / bound
            assert np.all(relative <= 1), (frame, relative.max())
            peak = max(peak, relative.max())
        for field in (*state[1:], *result[2:5]):
            np.testing.assert_array_equal(field[~enabled], 0)


def _frame(dtype, target, speed=0, state=None, **changes):
    model = dict(period=1, kp=1, ki=1, backcalc=1, integral_limit=16, speed_limit=8,
                 resistance=1, inductance=0, torque_constant=1, voltage_limit=12, current_limit=1)
    model.update(changes)
    return loop.step(np.ones((1, 1, 1), dtype), np.array([[speed]], dtype), np.array([[target]], dtype),
                     1., state=state, **model)


def test_release(dtype):
    state = None
    for _ in range(8):
        result = _frame(dtype, 4, state=state)
        np.testing.assert_array_equal(result.actuator_force, 1)
        state = result.state
    result = _frame(dtype, -1.5, state=state)
    np.testing.assert_array_equal(result.actuator_force, -.5)
    np.testing.assert_array_equal(result.state.integral, -.5)


def test_hold_and_actual_feedback(dtype):
    model = dict(period=3, inductance=1, ki=.25, backcalc=.25, voltage_limit=2)
    first = _frame(dtype, 2, **model)
    expected = 1 - math.exp(-1)
    scale = 16 * np.finfo(dtype).eps
    bias_error = abs(first.state.integral.item() - .75 * expected) / scale
    assert bias_error <= 1
    second = _frame(dtype, -8, 1.5, first.state, **model)
    assert not second.sampled.item()
    for actual, previous in zip(second.state[1:4], first.state[1:4], strict=True):
        np.testing.assert_array_equal(actual, previous)
    np.testing.assert_array_equal(second.voltage, 2)
    expected = .5 + (expected - .5) * math.exp(-1)
    force_error = abs(second.actuator_force.item() - expected) / scale
    assert force_error <= 1


def test_disable_restart(dtype):
    first = _frame(dtype, 3, period=5)
    off = _frame(dtype, 3, 4, first.state, period=5, enabled=False)
    for field in (*off.state, *off[1:]):
        np.testing.assert_array_equal(field, 0)
    restart = _frame(dtype, -2, state=off.state, period=5)
    assert restart.sampled.item()
    np.testing.assert_array_equal(restart.actuator_force, -1)
    np.testing.assert_array_equal(restart.state.remaining, 4)


def test_zero_ki(dtype):
    previous = _frame(dtype, 1).state
    result = _frame(dtype, -.25, state=previous, ki=0, inductance=1)
    np.testing.assert_array_equal(result.state.integral, 1)
    np.testing.assert_array_equal(result.state.current_request, -.25)


@pytest.mark.parametrize('speed,target,supply,amps', [
    (4, 6, 12, .5), (-4, -6, 12, -.5), (9, 11, 12, 0), (-9, 0, 12, 1),
    (2, 4, 2.25, .25), (-2, -4, 2.25, -.25), (5, 8, 2, -1), (0, 1, 0, 0),
])
def test_request_limits(dtype, speed, target, supply, amps):
    result = _frame(dtype, target, speed, voltage_limit=supply)
    np.testing.assert_array_equal(result.state.current_request, amps)
    np.testing.assert_array_equal(result.state.current, amps)
    np.testing.assert_array_equal(result.actuator_force, amps)


@pytest.mark.parametrize('invalid', [dict(period=0), dict(period=1.5), dict(period=True), dict(enabled=1),
                                     dict(speed_limit=0), dict(resistance=0), dict(inductance=-1),
                                     dict(backcalc=-1), dict(ki=np.nan), dict(current_limit=-1)])
def test_invalid_model(invalid):
    with pytest.raises(ValueError):
        _frame(np.float64, 0, **invalid)
