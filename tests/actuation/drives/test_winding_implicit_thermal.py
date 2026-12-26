from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.winding_implicit_thermal import reference as numpy_ref
from neuron_sim.actuation.drives.winding_implicit_thermal.reference import run


def _inputs(count):
    def ramp(first, last):
        return np.linspace(first, last, count * 2, dtype=np.float32).reshape(count, 2)

    return dict(voltage=ramp(36, -31), actuator_velocity=ramp(-8, 10), current=ramp(-2, 3),
                temperature=ramp(-20, 120), timestep=0.5, resistance=np.array([1.5, 3], np.float32),
                reference_temperature=20, temperature_coefficient=0.004, inductance=np.array([0, 0.25], np.float32),
                torque_constant=0.5, ambient=12, capacity=4, conductance=np.array([0.5, 0], np.float32))


def _compiled(leaf, data, folder):
    from tests.support import compiled
    from neuron_sim.actuation.drives.winding_implicit_thermal import kernel

    batches = []
    for index, args in enumerate(leaf.batches(kernel.bind(**data))):
        target = folder / str(index)
        target.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        for array in outputs:
            assert array.shape == args[0].shape
        assert all(array.dtype == np.float32 for array in outputs[:-1])
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    count, width = data['voltage'].shape
    fields = [np.concatenate(parts).reshape(-1, width)[:count] for parts in zip(*batches, strict=True)]
    return kernel.WindingResult(*fields[:-1], fields[-1].astype(bool))


def _check(actual, expected, data, reference):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    valid = expected.valid
    dt = np.float32(data['timestep'])
    emf = data['torque_constant'] * data['actuator_velocity']
    electric = data['inductance'] * (abs(expected.current) + abs(reference['current']))
    electric += dt * (abs(expected.resistance * expected.current) + abs(emf) + abs(data['voltage']))
    thermal = data['capacity'] * (abs(expected.temperature) + abs(reference['temperature']))
    thermal += dt * abs(data['conductance']) * (abs(expected.temperature) + abs(data['ambient'])) + expected.heat
    scales = [abs(field) + 1 for field in expected[:5]] + [64 * (electric + 1), 64 * (thermal + 1)]
    for name, value, ref, scale in zip(expected._fields[:-1], actual[:-1], expected[:-1], scales, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        np.testing.assert_array_equal(value[~valid], 0)
        error = abs(value[valid].astype(np.float64) - ref[valid])
        ratio = (error / (16 * np.finfo(np.float32).eps * scale[valid])).max(initial=0)
        assert ratio <= 1, name
    drop = actual.resistance * actual.current + emf - data['voltage']
    electrical = data['inductance'] * (actual.current - data['current']) + dt * drop
    cooled = dt * data['conductance'] * (actual.temperature - data['ambient'])
    residual = data['capacity'] * (actual.temperature - data['temperature']) + cooled - actual.heat
    np.testing.assert_array_equal(actual.electrical_residual[valid], electrical[valid])
    np.testing.assert_array_equal(actual.thermal_residual[valid], residual[valid])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('feedback', 1), ('small_step', 7), ('constant', 7), ('tail', 129),
                                        ('invalid', 129), ('parameter', 7), ('recurrence', 7)])
def test_winding(level, case, count, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.winding_implicit_thermal import kernel

    data = _inputs(count)
    if case == 'small_step':
        data.update(timestep=0.001)
    elif case == 'constant':
        data.update(temperature_coefficient=0, conductance=0)
    elif case == 'tail':
        data.update(timestep=1.5, temperature_coefficient=np.array([0.007, 0.002], np.float32))
    elif case == 'invalid':
        data['temperature'][0, 0] = -300
        data['voltage'][4, 1] = np.inf
        data['current'][128, 0] = np.nan
        data['actuator_velocity'][7, 0] = np.nan
        data['voltage'][8] = 0.5 * data['actuator_velocity'][8]
        data['current'][8] = 0
    elif case == 'parameter':
        data.update(capacity=np.array([0, 4], np.float32))
    reference = data.copy()
    steps = (0.125, 0.5, 0.01, 0.25) if case == 'recurrence' else (data['timestep'],)
    leaf = kernel.build(nu=2)
    for frame, dt in enumerate(steps):
        for inputs in (data, reference):
            inputs.update(timestep=dt)
            if case == 'recurrence':
                inputs.update(temperature_coefficient=0.002 * (frame + 1))
        expected = numpy_ref.run(**reference)
        if level == 'nki':
            with _testing.simulator_only():
                actual = kernel.run(**data)
        else:
            actual = _compiled(leaf, data, tmp_path / str(frame))
        _check(actual, expected, data, reference)
        if case == 'invalid':
            assert actual.valid[8].all()
            np.testing.assert_array_equal(actual.current[8], 0)
            np.testing.assert_array_equal(actual.heat[8], 0)
        data.update(current=actual.current, temperature=actual.temperature)
        reference.update(current=expected.current, temperature=expected.temperature)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype):
    return dict(voltage=np.array([[24]], dtype), actuator_velocity=np.array([[4]], dtype),
                current=np.array([[1]], dtype), temperature=np.array([[20]], dtype), timestep=0.5,
                resistance=2, reference_temperature=20, temperature_coefficient=0.004,
                inductance=0.125, torque_constant=0.5, ambient=20, capacity=4, conductance=0.25)


def reference(data, slot, history=None):
    """Eliminate heat via electrical work, then bracket signed current in Decimal."""
    array = data['voltage']

    def value(name):
        return Decimal(float(np.broadcast_to(np.asarray(data[name], array.dtype), array.shape)[slot]))

    volts, speed, initial, start, dt, rated, ref, alpha, inductance, constant, ambient, capacity, cooling = map(
        value, ('voltage', 'actuator_velocity', 'current', 'temperature', 'timestep', 'resistance',
                'reference_temperature', 'temperature_coefficient', 'inductance', 'torque_constant',
                'ambient', 'capacity', 'conductance'))
    if history is not None:
        initial, start = history
    source = volts - constant * speed + inductance * initial / dt

    def state(amps):
        energy = amps * (dt * source - inductance * amps)
        temp = (capacity * start + dt * cooling * ambient + energy) / (capacity + dt * cooling)
        return temp, rated * (1 + alpha * (temp - ref))

    low = Decimal(0)
    high = abs(source) / (inductance / dt + state(low)[1])
    for _ in range(140):
        trial = (low + high) / 2
        if trial * (inductance / dt + state(trial.copy_sign(source))[1]) < abs(source):
            low = trial
        else:
            high = trial
    amps = trial.copy_sign(source)
    temp, winding = state(amps)
    return amps, temp, winding, constant * amps, dt * winding * amps**2


def check(data, result, expected, history=None):
    dtype = data['voltage'].dtype
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert result.valid.shape == data['voltage'].shape
    for actual in result[:-1]:
        assert actual.dtype == dtype and actual.shape == result.valid.shape
    amps, temp, winding, _, heat = expected
    dt = dtype.type(data['timestep'])
    initial, start = data['current'], data['temperature']
    constant, inductance = data['torque_constant'], data['inductance']
    capacity, cooling = data['capacity'], data['conductance']
    emf = constant * data['actuator_velocity']
    drop = result.resistance * result.current + emf - data['voltage']
    electrical = inductance * (result.current - initial) + dt * drop
    cooled = dt * cooling * (result.temperature - data['ambient'])
    thermal = capacity * (result.temperature - start) + cooled - result.heat
    np.testing.assert_array_equal(result.electrical_residual, electrical)
    np.testing.assert_array_equal(result.thermal_residual, thermal)
    if history is not None:
        initial, start = map(float, history)
    electric_scale = inductance * (abs(amps) + abs(initial))
    electric_scale += dt * (abs(winding * amps) + abs(emf) + abs(data['voltage']))
    thermal_scale = capacity * (abs(temp) + abs(start)) + dt * cooling * (abs(temp) + abs(data['ambient'])) + heat
    errors = [abs(actual - target) / (abs(target) + 1) for actual, target in zip(result[:5], expected, strict=True)]
    errors.extend((abs(electrical) / (electric_scale + 1), abs(thermal) / (thermal_scale + 1)))
    ratio = np.max(errors) / (16 * np.finfo(dtype).eps)
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize('nenv, dt', [(1, 0.001), (7, 0.125), (129, 1.5)])
def test_mixed_batch(dtype, nenv, dt):
    data = inputs(dtype)
    data.update(timestep=dt, inductance=np.array([0, 0.25], dtype), resistance=np.array([1.5, 3], dtype),
                conductance=np.array([0.5, 0], dtype))
    for name, ends in [('temperature', (-20, 120)), ('current', (-2, 3)), ('voltage', (30, -24)),
                       ('actuator_velocity', (-8, 10))]:
        data[name] = np.linspace(*ends, 2 * nenv, dtype=dtype).reshape(nenv, 2)
    with localcontext() as context:
        context.prec = 55
        values = [reference(data, slot) for slot in np.ndindex(nenv, 2)]
    expected = np.array(values, np.float64).T.reshape(5, nenv, 2)
    check(data, run(**data), expected)


@pytest.mark.parametrize('volts', [-36, 36])
def test_same_step_feedback(dtype, volts):
    data = inputs(dtype)
    data['voltage'].fill(volts)
    with localcontext() as context:
        context.prec = 55
        expected = np.array(reference(data, (0, 0)), np.float64)[:, None, None]
    result = run(**data)
    check(data, result, expected)
    lagged = (0.125 + 0.5 * (volts - 2)) / (0.125 + 0.5 * 2)
    assert abs(result.current.item()) < abs(lagged)


def test_sustained_heating(dtype):
    data = inputs(dtype)
    history = None
    ratios = []
    with localcontext() as context:
        context.prec = 55
        for _ in range(32):
            expected = reference(data, (0, 0), history)
            result = run(**data)
            ratios.append(check(data, result, np.array(expected, np.float64)[:, None, None], history))
            history = expected[:2]
            assert result.temperature.item() > data['temperature'].item()
            data.update(current=result.current, temperature=result.temperature)


@pytest.mark.parametrize('inductance', [0, 0.125])
@pytest.mark.parametrize('conductance', [0, 2])
def test_constant_resistance(dtype, inductance, conductance):
    data = inputs(dtype)
    data.update(temperature_coefficient=0, inductance=inductance, conductance=conductance, ambient=12)
    amps = (inductance + 11) / (inductance + 1)
    heat = amps**2
    temp = (80 + heat + 6 * conductance) / (4 + 0.5 * conductance)
    expected = np.array([amps, temp, 2, amps / 2, heat])[:, None, None]
    check(data, run(**data), expected)


def test_zero_and_invalid_slots(dtype):
    data = inputs(dtype)
    for name in ('voltage', 'actuator_velocity', 'current', 'temperature'):
        data[name] = np.tile(data[name], (129, 2))
    data['voltage'].fill(2)
    data['current'].fill(0)
    data['temperature'][0, 0] = -300
    data['voltage'][4, 1] = np.inf
    data['current'][128, 0] = np.nan
    data['actuator_velocity'][7, 0] = np.nan
    valid = np.ones((129, 2), bool)
    valid[[0, 4, 128, 7], [0, 1, 0, 0]] = False
    result = run(**data)
    np.testing.assert_array_equal(result.valid, valid)
    for field, value in zip(result[:-1], (0, 20, 2, 0, 0, 0, 0), strict=True):
        np.testing.assert_array_equal(field, valid * value)


@pytest.mark.parametrize('name,bad', [('resistance', 0), ('inductance', -1), ('capacity', 0),
                                      ('conductance', -1), ('temperature_coefficient', -0.01),
                                      ('reference_temperature', np.nan), ('ambient', np.inf), ('torque_constant', -1)])
def test_invalid_parameter(dtype, name, bad):
    data = inputs(dtype)
    data[name] = bad
    result = run(**data)
    assert not result.valid.item()
    for field in result[:-1]:
        assert field.item() == 0


@pytest.mark.parametrize('name,bad', [('timestep', 0), ('timestep', -1), ('timestep', np.nan), ('timestep', [1]),
                                      ('temperature', np.ones(1)), ('voltage', np.ones((1, 1), np.int32)),
                                      ('capacity', [[2]])])
def test_invalid_contract(name, bad):
    data = inputs(np.float64)
    data[name] = bad
    with pytest.raises(ValueError):
        run(**data)
