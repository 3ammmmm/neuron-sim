"""Both execution levels advance their own motor history against the reference.

Independent constant-input and piecewise scalar circuit solutions.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.actuation.drives.motor_current import reference as numpy_ref
from neuron_sim.actuation.drives.motor_current import reference as motor_current
from neuron_sim.types import Model, Option


@pytest.fixture(params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.motor_current import kernel as motor

    if request.param == 'compiler':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import namespace
        compile_trn2 = namespace()['compile_trn2']

    def execute(kernel, inputs, step):
        data = motor.pack(**inputs)
        if request.param == 'nki':
            result = kernel.simulate(data)
            return motor.MotorCurrentResult(*(getattr(result, name) for name in kernel.writes))
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f'{step}-{index}'
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, tile in zip(kernel.writes, outputs, strict=True):
                assert tile.dtype == np.float32
                assert tile.shape[:2] == (128, kernel.G)
                assert tile.size == 128 * kernel.G * getattr(data, name).shape[1]
            batches.append(outputs)
        fields = zip(kernel.writes, zip(*batches, strict=True), strict=True)
        return motor.MotorCurrentResult(*(np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                                          for name, parts in fields))

    return execute


def _inputs(nenv):
    rng = np.random.default_rng(149 + nenv)
    return dict(actuator_moment=rng.choice([-1., -0.5, 0.5, 1.], (nenv, 4, 3)).astype(np.float32),
                qvel=rng.uniform(-2, 2, (nenv, 3)).astype(np.float32),
                voltage=rng.uniform(-5, 5, (nenv, 4)).astype(np.float32),
                previous=rng.uniform(-0.5, 0.5, (nenv, 4)).astype(np.float32), timestep=0.125,
                resistance=np.array([1, 2, 1.5, 0.75], np.float32),
                inductance=np.array([0, 0.5, 1, 0.125], np.float32),
                torque_constant=np.array([0.5, 1, 0.75, 0.25], np.float32),
                voltage_limit=np.array([2, 3, 0, 2], np.float32),
                current_limit=np.array([1, 1.5, 2, 0.75], np.float32))


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    moment = inputs['actuator_moment'].astype(float)
    scales = dict(actuator_velocity=np.abs(moment * inputs['qvel'][:, None, :]).sum(axis=2),
                  qfrc_actuator=np.abs(moment * expected.actuator_force[:, :, None]).sum(axis=1))
    for name in expected._fields:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.dtype == np.float32 and value.shape == ref.shape
        assert np.isfinite(value).all()
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, np.abs(ref.astype(float))))
        ratio = np.max(np.abs(value.astype(float) - ref) / bound)
        assert ratio <= 1, (name, ratio)
    np.testing.assert_array_equal(actual.voltage, expected.voltage)
    clipped = np.abs(expected.current) == inputs['current_limit']
    np.testing.assert_array_equal(actual.current[clipped], expected.current[clipped])
    np.testing.assert_array_equal(actual.current, actual.history)
    assert not np.shares_memory(actual.current, actual.history)
    assert not np.shares_memory(actual.history, inputs['previous'])


@pytest.mark.simulator
def test_nki_dispatch(monkeypatch):
    from neuron_sim.actuation.drives.motor_current import kernel as motor

    inputs = _inputs(129)
    expected = numpy_ref.run(**inputs)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('unexpected reference dispatch'))
    model = Model(Option(), {'nu': 4, 'nv': 3}, {}, {}, np.float32)
    data = motor.pack(**inputs)
    result = launcher.run_segment(model, data, 'motor_current', device='sim')
    info = launcher.last_run()
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('motor_current', 'kernel')
    assert info['instructions']['DMA'] == 2 * (len(motor.BINDING.reads) + len(motor.BINDING.writes))
    assert result.previous is data.previous
    _check(motor.MotorCurrentResult(*(getattr(result, name) for name in motor.BINDING.writes)), expected, inputs)
    _check(motor.run(**inputs), expected, inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['shared', 'zero_step', 'instant', 'locked', 'long_step'])
def test_step(launch, nenv, case):
    from neuron_sim.actuation.drives.motor_current import kernel as motor

    inputs = _inputs(nenv)
    if case == 'zero_step':
        inputs['timestep'] = 0
    elif case == 'instant':
        inputs['timestep'] = 0
        inputs['inductance'].fill(0)
    elif case == 'locked':
        inputs['current_limit'][1::2] = 0
        inputs['voltage_limit'][::2] = 0
    elif case == 'long_step':
        inputs['timestep'] = 20
    snapshot = {key: np.copy(value) for key, value in inputs.items()}
    result = launch(motor.build(SimpleNamespace(nu=4, nv=3)), inputs, 0)
    for name, value in snapshot.items():
        np.testing.assert_array_equal(inputs[name], value)
    _check(result, numpy_ref.run(**inputs), inputs)
    if case == 'zero_step':
        np.testing.assert_array_equal(result.current[:, 1:], inputs['previous'][:, 1:])


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['regeneration', 'tiny'])
def test_single(launch, case):
    from neuron_sim.actuation.drives.motor_current import kernel as motor

    inputs = dict(actuator_moment=np.array([[[2]]], np.float32), qvel=np.array([[7]], np.float32),
                  voltage=np.array([[3]], np.float32), previous=np.array([[0]], np.float32), timestep=0.,
                  resistance=np.array([2], np.float32), inductance=np.array([0], np.float32),
                  torque_constant=np.array([0.5], np.float32), voltage_limit=np.array([4], np.float32),
                  current_limit=np.array([5], np.float32))
    if case == 'tiny':
        inputs['qvel'].fill(0)
        inputs['inductance'].fill(0.5)
        inputs['torque_constant'].fill(2**30)
        inputs['timestep'] = 2**-32
    result = launch(motor.build(SimpleNamespace(nu=1, nv=1)), inputs, 0)
    _check(result, numpy_ref.run(**inputs), inputs)
    if case == 'regeneration':
        assert result.electrical_power.item() < 0 < result.copper_loss.item()


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_reversal_release_reset(launch, nenv):
    from neuron_sim.actuation.drives.motor_current import kernel as motor

    inputs = _inputs(nenv)
    kernel = motor.build(SimpleNamespace(nu=4, nv=3))
    reference = inputs['previous'].copy()
    saved = []
    inputs['qvel'].fill(0)
    inputs['current_limit'][1] = 1
    for step, dt in enumerate((0.5, 0.125, 0.0625, 0.25)):
        inputs['timestep'] = dt
        inputs['voltage'][:, 1] = (-1)**step * 12
        if step == 2:
            inputs['previous'][1::3, 1:] = 0
            reference[1::3, 1:] = 0
            inputs['inductance'][:] = (1, 0.25, 0, 0.5)
            inputs['resistance'] *= 1.25
            inputs['torque_constant'] *= 0.75
            inputs['voltage_limit'] += 0.5
            inputs['current_limit'] *= 1.5
        inputs['qvel'][:, 0] = step * 0.125
        previous = inputs['previous'].copy()
        expected = numpy_ref.run(**dict(inputs, previous=reference))
        actual = launch(kernel, inputs, step)
        _check(actual, expected, inputs)
        np.testing.assert_array_equal(inputs['previous'], previous)
        if step == 0:
            np.testing.assert_array_equal(actual.current[:, 1], 1)
        if step == 1:
            assert (np.abs(actual.current[:, 1]) < 1).all()
        saved.append((actual.history, actual.history.copy()))
        reference = expected.history.copy()
        inputs['previous'] = actual.history.copy() if step == 1 else actual.history
    for history, snapshot in saved:
        np.testing.assert_array_equal(history, snapshot)


def _single(dtype):
    return dict(actuator_moment=np.array([[[2]]], dtype), qvel=np.array([[0]], dtype),
                voltage=np.array([[3]], dtype), previous=np.array([[0.5]], dtype), timestep=0.0625,
                resistance=np.array([2], dtype), inductance=np.array([0.5], dtype),
                torque_constant=np.array([0.5], dtype), voltage_limit=np.array([4], dtype),
                current_limit=np.array([5], dtype))


def _reference_check(result, expected, dtype, scales=None):
    ratios = []
    for name, actual in result._asdict().items():
        reference = np.asarray(expected[name], float)
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = (scales or {}).get(name, np.abs(reference))
        bound = 16 * float(np.finfo(dtype).eps) * (scale + 1)
        ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1, (name, ratio)
        ratios.append(ratio)
    np.testing.assert_array_equal(result.current, result.history)
    assert not np.shares_memory(result.current, result.history)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [0, -2, 5])
def test_constant_voltage(dtype, speed):
    data = _single(dtype)
    data['qvel'].fill(speed)
    steady = (3 - speed) / 2
    for step in range(1, 25):
        result = motor_current.run(**data)
        current = steady + (0.5 - steady) * math.exp(-step / 4)
        _reference_check(result, dict(actuator_velocity=[[2 * speed]], voltage=[[3]], current=[[current]],
                                      actuator_force=[[current / 2]], qfrc_actuator=[[current]],
                                      electrical_power=[[3 * current]], copper_loss=[[2 * current**2]],
                                      history=[[current]]), dtype)
        data['previous'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_regeneration(dtype):
    data = _single(dtype)
    data['qvel'].fill(7)
    data['inductance'].fill(0)
    data['timestep'] = 0
    with np.errstate(all='raise'):
        result = motor_current.run(**data)
    _reference_check(result, dict(actuator_velocity=[[14]], voltage=[[3]], current=[[-2]], actuator_force=[[-1]],
                                  qfrc_actuator=[[-2]], electrical_power=[[-6]], copper_loss=[[8]], history=[[-2]]),
                     dtype)
    np.testing.assert_array_equal(result.electrical_power, result.copper_loss + data['qvel'] * result.qfrc_actuator)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_saturation_and_reversal(dtype, direction):
    data = _single(dtype)
    data['current_limit'].fill(1)
    data['voltage'].fill(direction * 12)
    data['timestep'] = 0.5
    first = motor_current.run(**data)
    np.testing.assert_array_equal(first.voltage, [[direction * 4]])
    np.testing.assert_array_equal(first.current, [[direction]])
    np.testing.assert_array_equal(first.qfrc_actuator, [[direction]])
    np.testing.assert_array_equal(first.electrical_power, [[4]])
    np.testing.assert_array_equal(first.copper_loss, [[2]])
    data.update(previous=first.history, timestep=0.125)
    data['voltage'] *= -1
    second = motor_current.run(**data)
    current = direction * (3 * math.exp(-0.5) - 2)
    _reference_check(second, dict(actuator_velocity=[[0]], voltage=[[-4 * direction]], current=[[current]],
                                  actuator_force=[[current / 2]], qfrc_actuator=[[current]],
                                  electrical_power=[[-4 * direction * current]], copper_loss=[[2 * current**2]],
                                  history=[[current]]), dtype)
    np.testing.assert_array_equal(first.history, [[direction]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_and_tiny_step(dtype):
    data = _single(dtype)
    data['timestep'] = 0
    np.testing.assert_array_equal(motor_current.run(**data).current, data['previous'])
    data['previous'].fill(0)
    data['timestep'] = 2**-32
    data['torque_constant'].fill(2**30)
    result = motor_current.run(**data)
    torque = -1.5 * math.expm1(-2**-30) * 2**30
    assert abs(result.actuator_force.item() - torque) <= 16 * np.finfo(dtype).eps * (abs(torque) + 1)


def _scalar_step(data, history):
    moment = data['actuator_moment'].astype(float)
    nenv, nu, nv = moment.shape
    velocity, voltage, current, force, power, loss = np.zeros((6, nenv, nu))
    load, load_scale = np.zeros((2, nenv, nv))
    speed_scale = np.zeros_like(velocity)
    for env in range(nenv):
        for motor in range(nu):
            arm = moment[env, motor]
            terms = [arm[axis] * float(data['qvel'][env, axis]) for axis in range(nv)]
            speed = velocity[env, motor] = math.fsum(terms)
            speed_scale[env, motor] = math.fsum(map(abs, terms))
            resistance, inductance, constant, vmax, imax = (
                float(data[key][motor]) for key in ('resistance', 'inductance', 'torque_constant',
                                                    'voltage_limit', 'current_limit'))
            applied = voltage[env, motor] = max(-vmax, min(vmax, float(data['voltage'][env, motor])))
            target = (applied - speed * constant) / resistance
            if inductance:
                decay = math.exp(-data['timestep'] / (inductance / resistance))
                target += (history[env, motor] - target) * decay
            amps = current[env, motor] = max(-imax, min(imax, target))
            force[env, motor] = amps * constant
            power[env, motor] = amps * applied
            loss[env, motor] = amps * amps * resistance
            for axis in range(nv):
                contribution = arm[axis] * force[env, motor]
                load[env, axis] += contribution
                load_scale[env, axis] += abs(contribution)
    expected = dict(actuator_velocity=velocity, voltage=voltage, current=current, actuator_force=force,
                    electrical_power=power, copper_loss=loss, qfrc_actuator=load, history=current)
    return expected, dict(actuator_velocity=speed_scale, qfrc_actuator=load_scale)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_recurrence(dtype, nenv):
    rng = np.random.default_rng(49)
    data = dict(actuator_moment=rng.choice([-1, -0.5, 0.5, 1], (nenv, 4, 3)).astype(dtype),
                previous=rng.uniform(-0.5, 0.5, (nenv, 4)).astype(dtype),
                resistance=np.array([1, 2, 1.5, 0.75], dtype), inductance=np.array([0, 0.5, 1, 0.125], dtype),
                torque_constant=np.array([0.5, 1, 0.75, 0.25], dtype), voltage_limit=np.array([2, 3, 0, 2], dtype),
                current_limit=np.array([1, 1.5, 2, 0.75], dtype))
    history = data['previous'].astype(float)
    for timestep in (0.125, 0.0625, 0.25, 0.5, 0.125):
        data.update(timestep=timestep, qvel=rng.uniform(-2, 2, (nenv, 3)).astype(dtype),
                    voltage=rng.uniform(-5, 5, (nenv, 4)).astype(dtype))
        expected, scales = _scalar_step(data, history)
        history_input = data['previous'].copy()
        with np.errstate(all='raise'):
            result = motor_current.run(**data)
        np.testing.assert_array_equal(data['previous'], history_input)
        _reference_check(result, expected, dtype, scales)
        history = expected['history']
        data['previous'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key,value', [('resistance', 0), ('resistance', -1), ('inductance', -1),
                                       ('torque_constant', np.nan), ('voltage_limit', -1), ('current_limit', -1),
                                       ('voltage', np.inf), ('previous', np.nan), ('timestep', -1),
                                       ('timestep', np.inf), ('timestep', [1])])
def test_invalid_input(dtype, key, value):
    data = _single(dtype)
    if key == 'timestep':
        data[key] = value
    else:
        data[key].fill(value)
    with pytest.raises(ValueError):
        motor_current.run(**data)
