"""Exercise the same closed loop on NKI and the compiled trn2 program."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_electrothermal import reference as numpy_ref
from neuron_sim.actuation.drives.drive_electrothermal.reference import run


def _case(case, nenv):
    data = inputs(np.float32, nenv)
    if case == 'cooling':
        data['temperature'][:] = 50
    elif case == 'blackout':
        data.update(bus_resistance=4)
    elif case == 'shared':
        data.update(actuator_moment=np.array([[[1.], [-2.], [3.]]], np.float32),
                    voltage=np.array([[18., -12., 12.]], np.float32),
                    temperature=np.array([[20., 40., 20.]], np.float32),
                    current=np.zeros((1, 3), np.float32), group=[1, 1, 0], bus_voltage=np.full((1, 2), 12, np.float32),
                    bus_resistance=1)
    else:
        rng = np.random.default_rng(196)

        def sample(low, high, *shape):
            return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

        data.update(actuator_moment=sample(-2, 2, 3, 2), qvel=sample(-3, 3, 2), voltage=sample(-18, 18, 3),
                    current=sample(-2, 2, 3), temperature=sample(24, 55, 3), bus_voltage=sample(6, 12, 2),
                    group=[1, 0, 1], resistance=[2, 1.5, 1], inductance=[.5, 0, 2], torque_constant=[.5, .25, .8],
                    capacity=[4, 5, 3], conductance=[2, 0, .25], bus_resistance=[.5, .25],
                    enabled=np.ones((nenv, 3), bool))
        if case == 'disabled':
            data['enabled'][::2, 1] = False
            for name in ('voltage', 'actuator_moment', 'current'):
                data[name][::2, 1] = np.nan
        elif case == 'bad':
            for row, name in enumerate(('voltage', 'actuator_moment', 'current', 'temperature', 'qvel', 'bus_voltage')):
                data[name][row, 0] = np.nan if row % 2 else np.inf
            data['bus_voltage'][6, 1] = -1
            data['bus_voltage'][7, 0] = 13
            data['enabled'][3, 0] = False
            data['actuator_moment'][127, 1, 0] = np.finfo(np.float32).max
            data['qvel'][127, 0] = 3
        elif case == 'regen':
            data['actuator_moment'][:, 1] = [2, 0]
            data['qvel'][:, 0] = 12
            data['voltage'][:, 1] = 2
            data['temperature'][:, 1] = 20
        elif case == 'short':
            data.update(timestep=1.e-5, inductance=[.02, .001, 1.])
    return data


def _compiled(kernel, frame, path):
    from tests.support import compiled

    chunks = {name: [] for name in kernel.writes}
    for index, args in enumerate(kernel.batches(frame)):
        folder = path / str(index)
        folder.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            assert tile.dtype == (np.int32 if name == 'bad_env' else np.float32)
            if name == 'bad_env':
                assert np.isin(tile, [0, 1]).all()
                tile = tile.astype(bool)
            chunks[name].append(tile.reshape(128 * kernel.G, *getattr(frame, name).shape[1:]))
    return frame.replace(**{name: np.concatenate(parts)[:frame.nenv] for name, parts in chunks.items()})


def _check(actual, expected, case, step):
    from neuron_sim.actuation.drives.drive_electrothermal import kernel as device

    assert device.BINDING.writes == expected._fields
    np.testing.assert_array_equal(actual.bad_env, expected.bad_env, strict=True)
    for name, target in zip(expected._fields[:-1], expected[:-1], strict=True):
        value = getattr(actual, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[expected.bad_env], 0.)
        error = np.abs(value.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('cooling', 1), ('blackout', 7), ('shared', 1), ('disabled', 7),
                                       ('bad', 129), ('feedback', 129), ('regen', 7), ('short', 7)])
def test_closed_loop(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_electrothermal import kernel as device

    data = _case(case, nenv)
    reference = numpy_ref.run
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('device invoked the reference'))
    model, frame = device.bind(**data)
    kernel = device.build(model)
    assert kernel is device.build(model)
    for step in (1, 2):
        if step == 2:
            command = data['voltage'].copy()
            if case in ('feedback', 'short', 'regen', 'disabled'):
                command *= -.375
            frame = frame.replace(voltage=command)
            data['voltage'] = command
            if case == 'feedback':
                data['conductance'] = [1., 2., 0.]
                enabled = data['enabled'].copy()
                enabled[1::3, 2] = False
                data['enabled'] = enabled
                frame = frame.replace(conductance=np.broadcast_to(np.array(data['conductance'], np.float32),
                                                                  command.shape), enabled=enabled)
        expected = reference(**data)
        if level == 'nki':
            frame, info = _conv.run_segment(model, frame, device.BINDING.segment)
            assert info['executed'] == 'simulator'
        else:
            frame = _compiled(kernel, frame, tmp_path / str(step))
        _check(frame, expected, case, step)
        if case == 'bad':
            np.testing.assert_array_equal(np.flatnonzero(frame.bad_env), [*range(8), 127])
            break
        if case == 'disabled':
            np.testing.assert_array_equal(frame.temperature[::2, 1], data['temperature'][::2, 1])
            np.testing.assert_array_equal(frame.actuator_force[::2, 1], 0.)
        if case == 'blackout':
            np.testing.assert_array_equal(frame.bus_voltage, 0 if step == 1 else 12)
            if step == 2:
                np.testing.assert_array_equal(frame.bus_current, 0.)
        if case == 'shared' and step == 1:
            np.testing.assert_array_equal(frame.current, [[4, -2, 4]])
            np.testing.assert_array_equal(frame.bus_voltage, [[8, 6]])
        if case == 'cooling':
            assert (frame.current.item() > 0) == (step == 2)
        if case == 'regen' and step == 1:
            assert (frame.bus_current[:, 0] < 0).all()
        data.update(current=expected.current, temperature=expected.temperature, bus_voltage=expected.bus_voltage)


def inputs(dtype=np.float64, nenv=1):
    return dict(actuator_moment=np.ones((nenv, 1, 1), dtype), qvel=np.zeros((nenv, 1), dtype),
                voltage=np.full((nenv, 1), 12, dtype), current=np.zeros((nenv, 1), dtype),
                temperature=np.full((nenv, 1), 20, dtype), bus_voltage=np.full((nenv, 1), 12, dtype),
                group=[0], timestep=0.5, resistance=2, inductance=0, torque_constant=0.5, current_limit=4,
                ambient=20, capacity=4, conductance=2, onset=30, cutoff=50, source_voltage=12, bus_resistance=0)


def advance(data):
    result = run(**data)
    data.update(current=result.current, temperature=result.temperature, bus_voltage=result.bus_voltage)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_heat_once_and_recover(dtype):
    data = inputs(dtype)
    data.update(conductance=0, timestep=2)
    cold = advance(data)
    assert cold.actuator_force.item() == 2
    assert cold.copper_loss.item() == 32
    assert cold.temperature.item() == 36
    data.update(conductance=2, timestep=0.5)
    warm = advance(data)
    assert 0 < warm.actuator_force.item() < cold.actuator_force.item()
    data['temperature'] = np.full((1, 1), 50, dtype)
    hot = advance(data)
    assert hot.actuator_force.item() == hot.copper_loss.item() == 0
    assert hot.cooling_power.item() == 60
    expected = 20 + 30 * math.exp(-0.25)
    assert abs(hot.temperature.item() - expected) <= 16 * np.finfo(dtype).eps * (expected + 1)
    assert advance(data).actuator_force.item() > 0


def test_old_temperature_changes_future_torque():
    data = inputs(nenv=2)
    data['temperature'][1] = 40
    data.update(inductance=0.5, conductance=0, timestep=0.25)
    first = advance(data)
    assert first.current[0, 0] > first.current[1, 0] == 2
    data['voltage'].fill(0)
    second = advance(data)
    assert second.actuator_force[0, 0] > second.actuator_force[1, 0] > 0


def test_sustained_overload():
    data = inputs()
    steps = [advance(data) for _ in range(32)]
    temperatures = np.array([step.temperature.item() for step in steps])
    forces = np.array([step.actuator_force.item() for step in steps])
    assert np.all(np.diff(temperatures) > 0)
    crossing = np.flatnonzero(temperatures > 30)[0]
    np.testing.assert_array_equal(forces[:crossing + 1], 2)
    assert np.all(np.diff(forces[crossing:]) < 0)
    assert 0 < forces[-1] < 2


def test_shared_supply_delayed_feedback():
    data = inputs()
    data.update(actuator_moment=np.array([[[1.], [-2.], [3.]]]), voltage=np.array([[18., -12., 12.]]),
                temperature=np.array([[20., 40., 20.]]), current=np.zeros((1, 3)), group=[1, 1, 0],
                bus_voltage=np.array([[12., 12.]]), bus_resistance=1)
    first = advance(data)
    np.testing.assert_array_equal(first.current, [[4, -2, 4]])
    np.testing.assert_array_equal(first.group_power, [[48, 72]])
    np.testing.assert_array_equal(first.bus_voltage, [[8, 6]])
    np.testing.assert_array_equal(first.qfrc_actuator, [[10]])
    second = advance(data)
    assert second.current[0, 0] == 2
    assert second.current[0, 2] > second.current[0, 0]
    np.testing.assert_array_equal(second.voltage, [[6, -6, 8]])


def test_regeneration_offsets_draw():
    data = inputs()
    data.update(actuator_moment=np.array([[[1.], [-1.]]]), qvel=np.array([[12.]]), voltage=np.array([[2., 6.]]),
                temperature=np.full((1, 2), 20.), current=np.zeros((1, 2)), group=[0, 0], bus_resistance=3)
    result = advance(data)
    np.testing.assert_array_equal(result.electrical_power, [[-4, 24]])
    assert result.bus_voltage.item() == 7
    data['enabled'] = [True, False]
    assert advance(data).bus_voltage.item() == 12


def test_blackout_reopens():
    data = inputs()
    data.update(bus_resistance=4)
    assert advance(data).bus_voltage.item() == 0
    dark = advance(data)
    assert dark.current.item() == dark.bus_current.item() == 0
    assert dark.bus_voltage.item() == 12


@pytest.mark.parametrize('field', ['temperature', 'current', 'voltage', 'actuator_moment', 'qvel', 'bus_voltage'])
def test_bad_row(field):
    data = inputs(nenv=7)
    data[field][3] = np.nan
    data['bus_voltage'][6] = -1
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.bad_env, [False, False, False, True, False, False, True])
    for value in result[:-1]:
        np.testing.assert_array_equal(value[[3, 6]], 0)
    np.testing.assert_array_equal(result.current[[0, 1, 2, 4, 5]], 4)


def test_disabled_open():
    data = inputs()
    data.update(enabled=False, bus_resistance=1)
    for name in ('current', 'voltage', 'actuator_moment'):
        data[name].fill(np.nan)
    data['temperature'].fill(45)
    result = run(**data)
    assert not result.bad_env.any()
    assert result.temperature.item() == 45
    assert result.bus_voltage.item() == 12
    for name, value in result._asdict().items():
        if name not in ('temperature', 'bus_voltage'):
            np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize(('field', 'value'), [('resistance', 0), ('inductance', -1), ('capacity', 0),
                                            ('conductance', -1), ('onset', 50), ('source_voltage', 0),
                                            ('group', [1]), ('enabled', 1), ('timestep', np.inf)])
def test_invalid_model(field, value):
    with pytest.raises(ValueError):
        run(**(inputs() | {field: value}))


def scalar(data, row, history):
    current, temperature, supply = history
    fields = {name: [] for name in ('actuator_velocity', 'voltage', 'available_current', 'current',
                                   'actuator_force', 'copper_loss', 'cooling_power', 'temperature', 'electrical_power')}
    loads = [[], []]
    powers = [[], []]
    for axis, group in enumerate(data['group']):
        old = temperature[axis]
        if not data['enabled'][row, axis]:
            for name, values in fields.items():
                values.append(old if name == 'temperature' else 0.)
            continue
        moment = data['actuator_moment'][row, axis].tolist()
        speed = sum(arm * float(data['qvel'][row, dof]) for dof, arm in enumerate(moment))
        bus = supply[group]
        volts = max(-bus, min(bus, float(data['voltage'][row, axis])))
        limit = 4 * bus / 12
        if old > 30:
            limit *= max(0, 1 - (old - 30) / 20)
        target = (volts - speed / 2) / 2
        inductance = data['inductance'][axis]
        amps = target if not inductance else target + (current[axis] - target) * math.exp(-1 / inductance)
        amps = max(-limit, min(limit, amps))
        watts = 2 * amps * amps
        equilibrium = 20 + watts / 2
        updated = equilibrium + (old - equilibrium) * math.exp(-0.25)
        values = speed, volts, limit, amps, amps / 2, watts, 2 * (old - 20), updated, volts * amps
        for output, value in zip(fields.values(), values, strict=True):
            output.append(value)
        for dof, arm in enumerate(moment):
            loads[dof].append(arm * amps / 2)
        powers[group].append(volts * amps)
    fields['qfrc_actuator'] = list(map(math.fsum, loads))
    fields['group_power'] = list(map(math.fsum, powers))
    fields['bus_current'] = [watts / supply[index] for index, watts in enumerate(fields['group_power'])]
    fields['bus_voltage'] = [12 - max(0, draw) / 4 for draw in fields['bus_current']]
    scales = {name: [sum(map(abs, terms)) for terms in lists]
              for name, lists in [('qfrc_actuator', loads), ('group_power', powers)]}
    return fields, scales


@pytest.mark.parametrize(('dtype', 'nenv'), [(np.float64, 7), (np.float32, 129)])
def test_scalar_trajectory(dtype, nenv):
    data = inputs(dtype, nenv)
    rng = np.random.default_rng(96)
    data.update(group=[1, 0, 1, 0], bus_resistance=0.25, inductance=[0., 0.5, 1., 2.],
                actuator_moment=rng.integers(-4, 5, (nenv, 4, 2)).astype(dtype) / 2,
                qvel=rng.integers(-4, 5, (nenv, 2)).astype(dtype) / 2,
                voltage=np.tile(np.array([16, -9, -15, 8], dtype), (nenv, 1)),
                enabled=rng.random((nenv, 4)) > 0.15, current=np.zeros((nenv, 4), dtype),
                temperature=np.tile(np.array([20, 24, 38, 55], dtype), (nenv, 1)),
                bus_voltage=np.tile(np.array([10, 12], dtype), (nenv, 1)))
    data['enabled'][0] = True
    data['enabled'][-2] = False
    data['voltage'][-1, 0] = np.inf
    data['enabled'][-1, 0] = True
    state = ('current', 'temperature', 'bus_voltage')
    history = list(zip(*(data[name].tolist() for name in state), strict=True))
    maximum = 0.
    for step in range(1, 9):
        before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = run(**data)
        for key, value in before.items():
            np.testing.assert_array_equal(data[key], value)
        assert result.bad_env.dtype == np.bool_
        np.testing.assert_array_equal(result.bad_env, np.arange(nenv) == nenv - 1)
        for value in result[:-1]:
            assert value.dtype == dtype
            np.testing.assert_array_equal(value[-1], 0)
        for row in range(nenv - 1):
            expected, scales = scalar(data, row, history[row])
            history[row] = expected['current'], expected['temperature'], expected['bus_voltage']
            for name, values in expected.items():
                actual = getattr(result, name)[row].astype(np.float64)
                scale = np.asarray(scales.get(name, np.abs(values)))
                bound = 16 * float(np.finfo(dtype).eps) * (scale + 1)
                ratio = np.max(abs(actual - values) / bound)
                assert ratio <= 1, (name, step, row, actual, values, ratio)
                maximum = max(maximum, ratio)
        data.update(current=result.current, temperature=result.temperature, bus_voltage=result.bus_voltage)
