import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.motor_power_off import reference as numpy_ref
from neuron_sim.actuation.drives.motor_power_off import reference as motor
from tests.support import compiled


def _launch(kernel, data, level, folder):
    nenv, nu, _ = data['actuator_moment'].shape
    fields = {name: np.broadcast_to(value, (nenv, nu)) if name not in ('actuator_moment', 'qvel', 'timestep')
              else value for name, value in data.items()}
    fields['timestep'] = np.full((nenv, 1), data['timestep'], np.float32)
    if level == 'trn2':
        compiler = compiled.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(path),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append([array.reshape(128 * kernel.G, -1) for array in outputs])
    return {name: np.concatenate(parts)[:nenv] for name, parts in zip(kernel.writes, zip(*chunks, strict=True),
                                                                     strict=True)}


def _check(actual, expected, data):
    assert tuple(actual) == expected._fields
    assert not np.shares_memory(actual['history'], actual['current'])
    np.testing.assert_array_equal(actual['current'], actual['history'])
    for name, reference in expected._asdict().items():
        result = actual[name]
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        scale = np.abs(reference.astype(float))
        if name == 'qfrc_actuator':
            scale = np.abs(data['actuator_moment'].astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        if name == 'actuator_velocity':
            scale = np.abs(data['actuator_moment'].astype(float) * data['qvel'][:, None, :]).sum(axis=2)
        error = np.abs(result.astype(float) - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], reference[worst])
    isolated = (~data['enabled'] & (data['terminal_mode'] == numpy_ref.OPEN) & (expected.current == 0))
    np.testing.assert_array_equal(actual['current'][isolated], 0)
    for name in ('supplied_energy', 'returned_energy', 'copper_loss'):
        assert np.all(actual[name] >= 0)
        np.testing.assert_array_equal(actual[name][getattr(expected, name) == 0], 0)


def _case(case, nenv):
    def rows(values):
        return np.tile(np.array(values, np.float32), (nenv, 1))

    data = dict(actuator_moment=np.tile(np.eye(2, dtype=np.float32), (nenv, 1, 1)), qvel=rows([1, -1]),
                voltage=rows([12, -12]), previous=rows([2, -2]), timestep=0.0625, resistance=2, inductance=1,
                torque_constant=0.5, bus_voltage=4, enabled=np.zeros((nenv, 2), bool),
                terminal_mode=np.full((nenv, 2), numpy_ref.OPEN, np.int32))
    if case == 'mixed':
        rng = np.random.default_rng(181)

        def sample(*shape):
            return rng.integers(-8, 9, size=(nenv, *shape)).astype(np.float32) / 4

        data.update(actuator_moment=sample(4, 2), qvel=sample(2), voltage=sample(4), previous=sample(4),
                    timestep=0.25, resistance=[1, 2, 1, 2], inductance=[0.5, 1, 0, 0.25],
                    torque_constant=[0.5, 0.25, 1, 0], bus_voltage=[2, 1, 4, 2],
                    enabled=sample(4) > 0, terminal_mode=rng.integers(2, size=(nenv, 4), dtype=np.int32))
    elif case == 'reversal':
        data['enabled'][:] = True
        data['previous'] *= -1
        data['timestep'] = 1.
    elif case == 'short':
        data['terminal_mode'][:] = numpy_ref.SHORT
        data.update(timestep=1., inductance=[1, 0])
    elif case == 'overspeed':
        data.update(qvel=rows([-14, 14]), timestep=1.)
        data['previous'][0] = 0
    elif case == 'instant':
        data.update(timestep=0., inductance=[1, 0])
        data['enabled'][:, 1] = True
    elif case == 'coast':
        data.update(bus_voltage=0, torque_constant=0)
    elif case == 'cutoff':
        data['timestep'] = 1.
    data['voltage'][~data['enabled']] = np.nan
    return data


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [
    ('freewheel', 1), ('overspeed', 7), ('short', 7), ('reversal', 1), ('cutoff', 7), ('instant', 1),
    ('coast', 7), ('mixed', 129), ('switch', 7), ('invalid', 7), ('tiny', 1), ('steady', 7),
])
def test_motor(level, case, nenv, tmp_path):
    from neuron_sim.actuation.drives.motor_power_off import kernel as motor

    data = _case(case, nenv)
    if case == 'tiny':
        data.update(timestep=1.e-6, previous=data['previous'] * 1.e-7)
    if case == 'steady':
        data.update(inductance=0.)
        data['terminal_mode'][:, 1] = numpy_ref.SHORT
    _, nu, nv = data['actuator_moment'].shape
    kernel = motor.build(nu=nu, nv=nv)
    reference = data.copy()
    sequence = [(False, numpy_ref.OPEN, 0.0625), (False, numpy_ref.SHORT, 0.25), (True, numpy_ref.OPEN, 0.5),
                (False, numpy_ref.OPEN, 1.), (False, numpy_ref.OPEN, 0.25), (True, numpy_ref.SHORT, 0.125)]
    for frame in range(len(sequence) if case == 'switch' else 1):
        if case == 'switch':
            enabled, mode, step = sequence[frame]
            data['enabled'][:] = enabled
            data['terminal_mode'][:] = mode
            data['voltage'][:] = [-3, 3] if enabled else np.nan
            data['timestep'] = reference['timestep'] = step
        if case == 'invalid':
            data['qvel'][1, 0] = np.nan
            data['previous'][3, 1] = np.inf
            data['terminal_mode'][5, 0] = 2
        actual = _launch(kernel, data, level, tmp_path / str(frame))
        if case == 'invalid':
            valid = np.arange(nenv) % 2 == 0
            for value in actual.values():
                np.testing.assert_array_equal(value[~valid], 0)
            actual = {name: value[valid] for name, value in actual.items()}
            reference = _case('freewheel', valid.sum())
        expected = numpy_ref.run(**reference)
        _check(actual, expected, reference)
        if case == 'reversal':
            assert np.all(actual['supplied_energy'] > 0) and np.all(actual['returned_energy'] > 0)
        if case == 'cutoff':
            assert np.all(actual['returned_energy'] > 0) and not actual['current'].any()
        if case == 'short':
            assert np.all(actual['mechanical_work'][:, 0] > 0)
            assert np.all(actual['mechanical_work'][:, 1] < 0)
        if case == 'instant':
            np.testing.assert_array_equal(actual['current'][:, 0], data['previous'][:, 0])
        if case == 'switch' and frame == 4:
            for name in kernel.writes[1:]:
                assert not actual[name].any()
        data['previous'] = actual['history']
        reference['previous'] = expected.history


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, speed=0, current=2, dt=0.125):
    return dict(actuator_moment=np.array([[[2]]], dtype), qvel=np.array([[speed]], dtype),
                voltage=np.array([[3]], dtype), previous=np.array([[current]], dtype), timestep=dt,
                resistance=2, inductance=1, torque_constant=0.5, bus_voltage=4,
                enabled=False, terminal_mode=motor.OPEN)


def _circuit(start, emf, command, enabled, mode, dt, resistance, inductance, bus):
    opened = not enabled and mode == motor.OPEN
    if opened and (not start or not inductance):
        return (0.,) * 5
    volts = min(bus, max(-bus, command)) if enabled else -math.copysign(bus, start) if opened else 0.
    steady = (volts - emf) / resistance
    tau = inductance / resistance
    offset = start - steady

    def current(time):
        return steady + offset * math.exp(-time / tau) if tau else steady

    def charge(time):
        return steady * time + tau * (start - current(time))

    end = current(dt)
    split = 0.
    if tau and start * end < 0:
        crossing = tau * math.log(-offset / steady)
        if opened:
            dt, end = crossing, 0.
        else:
            split = volts * charge(crossing)
    integral = charge(dt)
    heat = resistance * (steady**2 * dt + 2 * steady * tau * (start - end)
                         + tau * (offset**2 - (end - steady)**2) / 2)
    rest = volts * integral - split
    return end, integral, heat, max(0, split) + max(0, rest), max(0, -split) + max(0, -rest)


def _reference_check(data):
    dtype = data['qvel'].dtype
    dt = float(dtype.type(data['timestep']))
    previous = data['previous'].astype(float)
    moment = data['actuator_moment'].astype(float)
    shape = previous.shape

    def field(name):
        return np.broadcast_to(data[name], shape).astype(float)

    enabled = np.broadcast_to(data['enabled'], shape)
    mode = np.broadcast_to(data['terminal_mode'], shape)
    resistance, inductance, constant, bus = map(field, ('resistance', 'inductance', 'torque_constant', 'bus_voltage'))
    velocity = (moment * data['qvel'][:, None, :]).sum(axis=2)
    end, charge, loss, draw, returned = np.empty((5, *shape))
    for slot in np.ndindex(shape):
        end[slot], charge[slot], loss[slot], draw[slot], returned[slot] = _circuit(
            previous[slot], velocity[slot] * constant[slot], float(data['voltage'][slot]),
            enabled[slot], mode[slot], dt, resistance[slot], inductance[slot], bus[slot])
    force = constant * (charge / dt if dt else end)
    terms = moment * force[..., None]
    work = velocity * constant * charge
    expected = dict(actuator_velocity=velocity, current=end, actuator_force=force, qfrc_actuator=terms.sum(axis=1),
                    mechanical_work=work, copper_loss=loss, supplied_energy=draw, returned_energy=returned, history=end)
    result = motor.run(**data)
    ratios = []

    def compare(name, actual, reference, scale):
        bound = 16 * float(np.finfo(dtype).eps) * (scale + 1)
        ratio = np.max(np.abs(actual - reference) / bound)
        assert ratio <= 1, (name, ratio)
        ratios.append(float(ratio))

    for name, reference in expected.items():
        actual = getattr(result, name)
        assert actual.dtype == dtype and actual.shape == reference.shape
        scale = np.abs(terms).sum(axis=1) if name == 'qfrc_actuator' else np.abs(reference)
        compare(name, actual.astype(float), reference, scale)
    stored = inductance * previous**2 / 2
    remaining = inductance * result.current.astype(float)**2 / 2
    balance = (stored + result.supplied_energy - result.returned_energy - result.copper_loss
               - result.mechanical_work - remaining)
    compare('energy', balance, 0, stored + draw + returned + loss + abs(work) + inductance * end**2 / 2)
    assert np.all(result.copper_loss >= 0)
    np.testing.assert_array_equal(result.current, result.history)
    assert not np.shares_memory(result.history, result.current)
    np.testing.assert_array_equal(data['previous'], previous)
    return result


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('speed', [-5, -4, -1, 0, 2])
def test_freewheel_direction(dtype, direction, speed):
    data = _reference_case(dtype, speed * direction, 2 * direction, 0.0625)
    data['voltage'].fill(np.nan)
    result = _reference_check(data)
    assert 0 < direction * result.current.item() < 2
    assert result.returned_energy.item() > 0 and result.supplied_energy.item() == 0


@pytest.mark.parametrize('direction', [-1, 1])
def test_return_once(dtype, direction):
    data = _reference_case(dtype, 0, direction * 2, 1)
    result = _reference_check(data)
    assert result.current.item() == 0 and result.actuator_force.item() * direction > 0
    assert result.returned_energy.item() > 0
    data.update(previous=result.history, qvel=np.array([[-8 * direction]], dtype))
    idle = _reference_check(data)
    for field in idle[1:]:
        assert not field.any()


@pytest.mark.parametrize('speed', [-7, 0, 1])
def test_split_freewheel(dtype, speed):
    data = _reference_case(dtype, speed, 1, 0.5)
    whole = _reference_check(data)
    data.update(timestep=0.0625)
    first = _reference_check(data)
    data.update(previous=first.history, timestep=0.4375)
    last = _reference_check(data)
    if speed == -7:
        assert last.current.item() > 1
    else:
        assert last.current.item() == 0
    ratios = []
    for total, part, rest in zip(whole[4:8], first[4:8], last[4:8], strict=True):
        error = abs(total.item() - part.item() - rest.item())
        ratios.append(error / (16 * float(np.finfo(dtype).eps) * (1 + abs(total.item()))))
    assert max(ratios) <= 1


def test_zero_bus_decay(dtype):
    data = _reference_case(dtype, 3, -2, 0.5)
    data.update(bus_voltage=0, torque_constant=0)
    result = _reference_check(data)
    assert -2 < result.current.item() < 0
    assert result.actuator_force.item() == result.returned_energy.item() == 0
    assert result.copper_loss.item() > 0


@pytest.mark.parametrize('speed', [-3, 0, 3])
@pytest.mark.parametrize('current', [0, 1])
def test_short(dtype, speed, current):
    data = _reference_case(dtype, speed, current, 1)
    data.update(terminal_mode=motor.SHORT)
    result = _reference_check(data)
    assert result.returned_energy.item() == result.supplied_energy.item() == 0
    if speed:
        assert result.current.item() * speed < 0
    elif not current:
        assert not result.copper_loss.any() and not result.current.any()


@pytest.mark.parametrize('direction', [-1, 1])
def test_driven_reversal(dtype, direction):
    data = _reference_case(dtype, direction, -direction, 1)
    data.update(enabled=True)
    data['voltage'].fill(12 * direction)
    result = _reference_check(data)
    assert result.supplied_energy.item() > 0 and result.returned_energy.item() > 0


def test_switch_and_reenable(dtype):
    data = _reference_case(dtype, 1, 0, 0.5)
    for enabled, mode, duration in [(True, motor.SHORT, 0.5), (False, motor.OPEN, 0.0625),
                                    (False, motor.SHORT, 0.25), (True, motor.OPEN, 0.25),
                                    (False, motor.OPEN, 1), (True, motor.SHORT, 0.125)]:
        data.update(enabled=enabled, terminal_mode=mode, timestep=duration)
        data['previous'] = _reference_check(data).history


@pytest.mark.parametrize(('enabled', 'mode'), [(True, motor.OPEN), (False, motor.SHORT), (False, motor.OPEN)])
@pytest.mark.parametrize('inductance', [0, 1])
def test_zero_step(dtype, enabled, mode, inductance):
    data = _reference_case(dtype, 2, -1.5, 0)
    data.update(enabled=enabled, terminal_mode=mode, inductance=inductance)
    result = _reference_check(data)
    if inductance:
        np.testing.assert_array_equal(result.current, data['previous'])
    for energy in result[4:8]:
        assert not energy.any()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_transmission(dtype, nenv):
    rng = np.random.default_rng(81)

    def sample(*shape):
        return rng.integers(-8, 9, size=shape).astype(dtype) / 4

    data = dict(actuator_moment=sample(nenv, 4, 2), qvel=sample(nenv, 2), voltage=sample(nenv, 4),
                previous=sample(nenv, 4), timestep=0.25, resistance=[1, 2, 1, 2], inductance=[0.5, 1, 0, 0.25],
                torque_constant=[0.5, 0.25, 1, 0], bus_voltage=[2, 1, 4, 2], enabled=sample(nenv, 4) > 0,
                terminal_mode=rng.integers(2, size=(nenv, 4)))
    result = _reference_check(data)
    data['previous'][-1] += 2
    changed = _reference_check(data)
    for original, updated in zip(result, changed, strict=True):
        np.testing.assert_array_equal(original[:-1], updated[:-1])


@pytest.mark.parametrize(('name', 'value'), [('resistance', 0), ('inductance', -1), ('bus_voltage', -1),
                                            ('terminal_mode', 2), ('enabled', 1), ('timestep', -1),
                                            ('torque_constant', np.inf)])
def test_invalid(dtype, name, value):
    data = _reference_case(dtype)
    data[name] = value
    with pytest.raises(ValueError):
        motor.run(**data)
