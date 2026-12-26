"""Independent histories against both physical NKI execution paths.

Independent scalar mass and total-energy balance for the air drive.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.pneumatic_drive import reference as numpy_ref
from neuron_sim.actuation.drives.pneumatic_drive import reference as pneumatic_drive
from tests.support import compiled as compiled_support


def _inputs(count):
    rng = np.random.default_rng(122)
    shape = (count, 3)
    return dict(mass=rng.uniform(.0028, .0032, shape).astype(np.float32),
                temperature=rng.uniform(290, 320, shape).astype(np.float32),
                actuator_moment=rng.uniform(-2, 2, (*shape, 2)).astype(np.float32),
                ctrl=[1.5, -.75, 0], actuator_length=0., next_length=0., dt=.002,
                piston_area=[.003, .004, .005], dead_volume=.001, inlet_area=3e-6, exhaust_area=4e-6,
                supply_pressure=[600000, 365000, 160000], supply_temperature=340.,
                exhaust_pressure=[90000, 180000, 400000], back_pressure=[110000, 270000, 350000],
                ambient=[280, 330, 301], conductance=0.)


def _bad_inputs(data):
    for row, (name, value) in enumerate((('ctrl', np.nan), ('ambient', np.inf), ('next_length', -1.),
                                        ('temperature', np.nan), ('mass', -1.), ('actuator_length', -1.),
                                        ('next_length', 2.), ('inlet_area', -1.))):
        data[name] = np.broadcast_to(data[name], data['mass'].shape).astype(np.float32)
        data[name][row, row % 3] = value
    data['actuator_moment'][8, 1, 1] = np.inf
    data['actuator_moment'][9, 2, 0] = np.finfo(np.float32).max
    data['mass'][10, 0] = 0.


def _compare(actual, expected, data, step):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    mask = expected.valid
    errors = {}

    def check(name, got, ref, scale=None, rounds=1):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        np.testing.assert_array_equal(got[~np.isfinite(ref)], ref[~np.isfinite(ref)])
        finite = np.isfinite(ref)
        magnitude = np.abs(ref.astype(float)) if scale is None else scale
        bound = 16 * float(np.finfo(np.float32).eps) * rounds * (magnitude[finite] + 1)
        errors[name] = float(np.max(np.abs(got[finite].astype(float) - ref[finite]) / bound, initial=0))
        assert errors[name] <= 1, (name, step, errors)

    for name in ('mass', 'temperature', 'pressure', 'mass_in', 'mass_out', 'actuator_force'):
        got, ref = getattr(actual, name), getattr(expected, name)
        np.testing.assert_array_equal(got[~mask], ref[~mask])
        if name in ('mass_in', 'mass_out'):
            np.testing.assert_array_equal(got == 0, ref == 0)
        scale = None
        if name == 'actuator_force':
            area = np.asarray(data['piston_area'], np.float32)
            scale = (expected.pressure.astype(float) + np.asarray(data['back_pressure'], np.float32)) * area
        check(name, got, ref, scale)
    moment = np.where(mask[..., None], data['actuator_moment'], 0.)
    terms = moment.astype(float) * expected.actuator_force[..., None]
    check('qfrc_actuator', actual.qfrc_actuator, expected.qfrc_actuator, abs(terms).sum(axis=1), step)
    check('internal_energy', actual.mass[mask] * 717.5 * actual.temperature[mask],
          expected.mass[mask] * 717.5 * expected.temperature[mask])


def _launch(level, data, folder):
    from neuron_sim.actuation.drives.pneumatic_drive import kernel
    from tests.support.kernel_contract_checks import simulator_only

    if level == 'nki':
        with simulator_only():
            return kernel.run(**data)
    tools = compiled_support.namespace()

    def compiled(program, *args):
        destination = folder / str(launch.call_count)
        destination.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(destination),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    with (patch.object(kernel.conv.Kernel, 'simulate_batch', autospec=True, side_effect=compiled) as launch,
          patch('nki.simulate', side_effect=AssertionError)):
        result = kernel.run(**data)
    assert launch.call_count == (len(data['mass']) + 127) // 128
    return result


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('sealed', 1), ('ports', 7), ('heat', 7), ('budget', 7), ('invalid', 11), ('tail', 129), ('history', 7), ('arm', 3),
])
def test_drive(level, case, count, tmp_path):
    data = _inputs(count)
    if case == 'sealed':
        data.update(ctrl=0., next_length=[-.02, 0., .03])
    elif case == 'ports':
        data.update(ctrl=[[2., -.5, -1.]] * 3 + [[-2., .75, 1.]] * 4)
    elif case == 'heat':
        data.update(ctrl=0., conductance=[15., 50., 0.])
    elif case == 'budget':
        data.update(ctrl=-1., exhaust_pressure=0., exhaust_area=[1., .0004, .00002])
    elif case == 'invalid':
        _bad_inputs(data)
    elif case == 'tail':
        data['actuator_moment'][127, 0, 0] = np.nan
        data['mass'][128, 2] = .004
        data.update(next_length=[-.01, .005, .01])
    elif case == 'arm':
        data.update(mass=data['mass'][:, :1], temperature=data['temperature'][:, :1], ctrl=[[1.], [-1.], [0.]],
                    actuator_moment=np.tile([[[1.25, 0., -2.]]], (count, 1, 1)).astype(np.float32),
                    supply_pressure=350000., exhaust_pressure=100000., piston_area=.004, back_pressure=310000.,
                    ambient=300.)
    reference = data.copy()
    rng = np.random.default_rng(220)
    for frame in range(6 if case == 'history' else 1):
        if case == 'history':
            data.update(ctrl=np.roll([1.2, -.6, 0.], frame), conductance=6.,
                        next_length=rng.uniform(-.004, .004, (count, 3)).astype(np.float32))
            reference.update({key: data[key] for key in ('ctrl', 'conductance', 'next_length')})
        expected = numpy_ref.run(**reference)
        actual = _launch(level, data, tmp_path / str(frame))
        _compare(actual, expected, data, frame + 1)
        if case == 'budget':
            assert not actual.valid[:, 0].any() and actual.valid[:, 1:].all()
        elif case == 'invalid':
            assert (~actual.valid).sum() == 11
        elif case == 'tail':
            assert (~actual.valid).sum() == 1 and actual.valid[128].all()
        else:
            assert actual.valid.all()
        for state, result in ((data, actual), (reference, expected)):
            state.update(mass=result.mass, temperature=result.temperature, actuator_length=state['next_length'])


def _reference_inputs(dtype, count=1):
    shape = (count, 3)
    return dict(mass=np.full(shape, 0.003, dtype), temperature=np.full(shape, 300, dtype),
                ctrl=np.array([0.5, -0.75, 0], dtype), actuator_length=0, next_length=0,
                actuator_moment=np.tile(np.array([[1, -2], [0.5, 1], [-1, 0]], dtype), (count, 1, 1)),
                dt=0.002, dead_volume=0.001, piston_area=0.004, inlet_area=3e-6, exhaust_area=4e-6,
                supply_pressure=600000, supply_temperature=340, exhaust_pressure=100000, back_pressure=105000,
                ambient=280, conductance=0)


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio
    return ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('back', [0, 258300, 400000])
def test_static_pressure(dtype, back):
    data = _reference_inputs(dtype)
    data.update(ctrl=0, back_pressure=back)
    result = pneumatic_drive.run(**data)
    assert result.valid.all()
    np.testing.assert_array_equal(result.mass, data['mass'])
    np.testing.assert_array_equal(result.temperature, data['temperature'])
    assert not result.mass_in.any() and not result.mass_out.any()
    pressure = data['mass'].astype(float) * 287 * 300 / float(dtype(0.001))
    force = (pressure - back) * float(dtype(0.004))
    scale = (pressure + back) * float(dtype(0.004))
    ratios = [_check(result.pressure, pressure), _check(result.actuator_force, force, scale)]
    moment = data['actuator_moment'][0].astype(float)
    ratios.append(_check(result.qfrc_actuator, force @ moment, scale @ abs(moment)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sealed_motion(dtype):
    data = _reference_inputs(dtype)
    data.update(ctrl=0, dead_volume=1 / 1024, piston_area=1 / 128, next_length=[-1 / 32, 0, 1 / 32])
    result = pneumatic_drive.run(**data)
    assert result.valid.all()
    np.testing.assert_array_equal(result.mass, data['mass'])
    assert not result.mass_in.any() and not result.mass_out.any()
    expected = np.array([[330, 300, 270]], float)
    pressure = data['mass'].astype(float) * 287 * expected * 1024 / [0.75, 1, 1.25]
    max(_check(result.temperature, expected), _check(result.pressure, pressure))


def _nozzle(area, high, low, kelvin):
    if high <= low:
        return 0.0
    ratio = low / high
    if ratio <= (5 / 6) ** 3.5:
        flux = math.sqrt(1.4) * (5 / 6) ** 3
    else:
        flux = math.sqrt(7 * (ratio ** (10 / 7) - ratio ** (12 / 7)))
    return area * high * flux / math.sqrt(287 * kelvin)


def _balance(mass, temp, ctrl, volume, end_volume, area, dt, supply, sink, back, inlet, exhaust):
    pressure = mass * 287 * temp / volume
    gain = min(1, abs(ctrl))
    incoming = gain * _nozzle(inlet, supply, pressure, 340) if ctrl > 0 else 0.0
    outgoing = gain * _nozzle(exhaust, pressure, sink, temp) if ctrl < 0 else 0.0
    energy = mass * 717.5 * temp
    energy += dt * (1004.5 * (340 * incoming - temp * outgoing) + 6 * (280 - temp))
    energy -= pressure * (end_volume - volume)
    mass += incoming * dt - outgoing * dt
    temp = energy / (mass * 717.5)
    pressure = 0.4 * energy / end_volume
    return mass, temp, pressure, incoming, outgoing, area * (pressure - back)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_scalar_history(dtype, count):
    data = _reference_inputs(dtype, count)
    rng = np.random.default_rng(220)
    shape = (count, 3)
    data.update(mass=rng.uniform(0.0028, 0.0032, shape).astype(dtype),
                temperature=rng.uniform(290, 320, shape).astype(dtype), conductance=6,
                actuator_moment=rng.uniform(-2, 2, (*shape, 2)).astype(dtype),
                supply_pressure=[600000, 375000, 160000], exhaust_pressure=[90000, 180000, 400000],
                piston_area=[0.003, 0.004, 0.005], back_pressure=[110000, 270000, 350000])
    ref_mass, ref_temp = data['mass'].astype(float), data['temperature'].astype(float)
    dead, dt, inlet, exhaust = (float(dtype(data[key])) for key in ('dead_volume', 'dt', 'inlet_area', 'exhaust_area'))
    moment = data['actuator_moment'].astype(float)
    peak = 0
    for frame in range(10):
        data['ctrl'] = np.roll(np.array([1.5, -0.4, 0, 0.65, -2], dtype), frame)[
            np.arange(count * 3).reshape(shape) % 5]
        data['next_length'] = rng.uniform(-0.004, 0.004, shape).astype(dtype)
        result = pneumatic_drive.run(**data)
        assert result.valid.dtype == np.bool_ and result.valid.all()
        assert all(field.dtype == dtype for field in result[:-1])
        reference = np.empty((6, *shape))
        lengths = np.broadcast_to(data['actuator_length'], shape)
        for row, slot in np.ndindex(shape):
            area = float(dtype(data['piston_area'][slot]))
            reference[:, row, slot] = _balance(
                ref_mass[row, slot], ref_temp[row, slot], float(data['ctrl'][row, slot]),
                dead + area * float(lengths[row, slot]), dead + area * float(data['next_length'][row, slot]),
                area, dt, data['supply_pressure'][slot], data['exhaust_pressure'][slot],
                data['back_pressure'][slot], inlet, exhaust)
        for actual, expected in zip(result[:5], reference[:5], strict=True):
            peak = max(peak, _check(actual, expected))
        for actual, expected in zip(result[3:5], reference[3:5], strict=True):
            assert np.array_equal(actual == 0, expected == 0)
        scale = (reference[2] + data['back_pressure']) * np.array(data['piston_area'], dtype).astype(float)
        peak = max(peak, _check(result.actuator_force, reference[5], scale))
        terms = reference[5, ..., None] * moment
        peak = max(peak, _check(result.qfrc_actuator, terms.sum(axis=1), abs(terms).sum(axis=1) * (frame + 1)))
        ref_mass, ref_temp = reference[:2]
        data.update(mass=result.mass, temperature=result.temperature, actuator_length=data['next_length'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sonic_limit_and_reverse_block(dtype):
    data = _reference_inputs(dtype)
    data.update(ctrl=[1, -1, -1], exhaust_pressure=[0, 0, 500000])
    full = pneumatic_drive.run(**data)
    data.update(ctrl=[4, -3, 1], supply_pressure=[600000, 600000, 100000], exhaust_pressure=100000)
    clipped = pneumatic_drive.run(**data)
    assert full.mass_in[0, 0] > 0 and full.mass_out[0, 1] > 0
    assert full.mass_in[0, 2] == full.mass_out[0, 2] == 0
    for before, after in zip(full, clipped, strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key,bad', [('actuator_length', -1), ('next_length', -1), ('dead_volume', 0),
                                     ('ctrl', np.nan), ('supply_temperature', 0), ('exhaust_pressure', -1),
                                     ('conductance', np.inf), ('mass', -1), ('temperature', np.nan),
                                     ('actuator_moment', np.nan), ('next_length', 2), ('exhaust_area', 1)])
def test_invalid_slot(dtype, key, bad):
    data = _reference_inputs(dtype, 7)
    moment = data['actuator_moment'].copy()
    moment[3, 1] = 0
    baseline = pneumatic_drive.run(**(data | {'actuator_moment': moment}))
    if key != 'actuator_moment':
        data[key] = np.broadcast_to(np.asarray(data[key], dtype), (7, 3)).copy()
    data[key][3, 1] = bad
    original = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pneumatic_drive.run(**data)
    valid = np.ones((7, 3), bool)
    valid[3, 1] = False
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_array_equal(result.qfrc_actuator, baseline.qfrc_actuator)
    for actual, expected in zip(result[:6], baseline[:6], strict=True):
        np.testing.assert_array_equal(actual[valid], expected[valid])
    for key in ('mass', 'temperature'):
        np.testing.assert_array_equal(getattr(result, key)[~valid], original[key][~valid])
    assert all(field[3, 1] == 0 for field in result[2:6])
    for name, value in original.items():
        np.testing.assert_array_equal(data[name], value)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key,value', [('dt', 0), ('dt', np.inf), ('temperature', [300]), ('actuator_moment', [[1]])])
def test_contract(dtype, key, value):
    data = _reference_inputs(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        pneumatic_drive.run(**data)
