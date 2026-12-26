"""Independent midpoint quadrature and bisection for variable heat capacity.

Run identical particle batches through both NKI execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve.reference import run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, shape=(1, 1)):
    return dict(mass=np.full(shape, 2, dtype), temperature=np.full(shape, 1, dtype),
                heat=np.zeros(shape, dtype), material=np.zeros(shape, np.int32), valid=np.ones(shape, bool),
                knot_temperature=np.array([[0, 2, 4, 6], [-2, 1, 3, 7]], dtype),
                specific_heat=np.array([[2, 4, 4, 2], [3, 3, 1, 5]], dtype),
                reference_temperature=np.array([1, 5], dtype), reference_enthalpy=np.array([8, -2], dtype))


def _integral(knots, capacity, start, end):
    lower, upper = sorted((start, end))
    edges = np.concatenate(([lower], knots[(knots > lower) & (knots < upper)], [upper]))
    midpoint = (edges[1:] + edges[:-1]) / 2
    area = np.dot(np.diff(edges), np.interp(midpoint, knots, capacity))
    return area if end >= start else -area


def _invert(knots, capacity, start, increment):
    radius = abs(increment) / min(capacity) + 1
    lower, upper = start - radius, start + radius
    for _ in range(64):
        middle = (lower + upper) / 2
        if _integral(knots, capacity, start, middle) < increment:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def _check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = abs(expected)
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert ratio.max() <= 1, ratio.max()
    return ratio.max()


@pytest.mark.parametrize(('heat', 'final', 'segment'), [
    (-13, -2, -1), (-5, 0, 0), (-2.75, .5, 0), (0, 1, 0), (7, 2, 1),
    (15, 3, 1), (23, 4, 2), (30, 5, 2), (35, 6, 3), (43, 8, 3),
])
def test_exact_ledger_and_reverse(dtype, heat, final, segment):
    case = _reference_case(dtype)
    case['heat'].fill(heat)
    result = run(**case)
    expected = ([[5.5, 11.5, 19.5, 25.5], [-19, -10, -6, 6]], [[8]], [[8 + heat / 2]],
                [[segment]], [[final]], [[16]], [[heat]], [[16 + heat]], [heat])
    for field, value in zip(result, expected, strict=True):
        kind = np.int32 if field is result.segment else dtype
        np.testing.assert_array_equal(field, np.asarray(value, kind), strict=True)
    case.update(temperature=result.particle_temperature, heat=-case['heat'])
    back = run(**case)
    np.testing.assert_array_equal(back.particle_temperature, [[1]])
    np.testing.assert_array_equal(back.particle_energy, [[16]])
    np.testing.assert_array_equal(back.segment, [[0]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_materials(dtype, nenv):
    case = _reference_case(dtype, (nenv, 5))
    rng = np.random.default_rng(67)
    for name, low, high in [('temperature', -2, 8), ('mass', .5, 4), ('heat', -25, 25)]:
        case[name][:] = rng.uniform(low, high, case[name].shape)
    case['material'][:] = rng.integers(0, 2, case['mass'].shape)
    for field in case.values():
        field.flags.writeable = False
    result = run(**case)
    mass, temperature, heat, knots, capacity, ref_temp, ref_h = (
        case[key].astype(float) for key in ('mass', 'temperature', 'heat', 'knot_temperature',
                                            'specific_heat', 'reference_temperature', 'reference_enthalpy'))
    initial = np.empty_like(mass)
    knot_h = np.empty_like(knots)
    for row, curve_knots in enumerate(knots):
        knot_h[row] = [ref_h[row] + _integral(curve_knots, capacity[row], ref_temp[row], node)
                       for node in curve_knots]
    final = np.empty_like(mass)
    recovered = np.empty_like(mass)
    segment = np.empty(mass.shape, np.int32)
    for slot in np.ndindex(mass.shape):
        row = case['material'][slot]
        curve = knots[row], capacity[row]
        initial[slot] = ref_h[row] + _integral(*curve, ref_temp[row], temperature[slot])
        final[slot] = _invert(*curve, temperature[slot], heat[slot] / mass[slot])
        segment[slot] = np.searchsorted(knots[row], final[slot], side='right') - 1
        recovered[slot] = mass[slot] * _integral(*curve, temperature[slot], float(result.particle_temperature[slot]))
    np.testing.assert_array_equal(result.segment, segment, strict=True)
    np.testing.assert_array_equal(result.particle_heat, case['heat'], strict=True)
    if dtype == np.float32:
        boundaries = knot_h[case['material']]
        distance = abs((initial + heat / mass)[..., None] - boundaries)
        near = (distance < 16 * np.finfo(dtype).eps * (abs(boundaries) + 1)).any(axis=-1)
        assert near.mean() <= .01
    scale = abs(initial) + abs(heat / mass)
    _check(result.knot_enthalpy, knot_h, dtype)
    _check(result.initial_specific_enthalpy, initial, dtype)
    _check(result.specific_enthalpy, initial + heat / mass, dtype, scale)
    _check(result.initial_energy, mass * initial, dtype)
    _check(result.particle_energy, mass * initial + heat, dtype, mass * scale)
    _check(result.external_heat, heat.sum(axis=1), dtype, abs(heat).sum(axis=1))
    _check(result.particle_temperature, final, dtype)
    energy_scale = abs(initial * mass) + abs(initial * mass + heat)
    ratio = abs(recovered - heat) / (16 * np.finfo(dtype).eps * (1 + energy_scale))
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('reference', [-4, 0, 3, 6, 10])
def test_constant_curve(dtype, reference):
    case = _reference_case(dtype, (1, 3))
    case['specific_heat'].fill(3)
    case['reference_temperature'].fill(reference)
    case['mass'][:] = [.5, 2, 4]
    case['heat'].fill(12)
    result = run(**case)
    np.testing.assert_array_equal(result.knot_enthalpy, case['reference_enthalpy'][:, None]
                                  + 3 * (case['knot_temperature'] - reference))
    np.testing.assert_array_equal(result.particle_temperature, [[9, 3, 2]])
    np.testing.assert_array_equal(result.segment, [[3, 1, 1]])
    np.testing.assert_array_equal(result.initial_specific_enthalpy, np.full((1, 3), 8 + 3 * (1 - reference)))


def test_large_enthalpy_datum(dtype):
    case = _reference_case(dtype, (1, 3))
    case['reference_enthalpy'].fill(2 ** (np.finfo(dtype).nmant + 7))
    case['heat'][:] = [-5, 15, 35]
    result = run(**case)
    np.testing.assert_array_equal(result.particle_temperature, [[0, 3, 6]])
    np.testing.assert_array_equal(result.segment, [[0, 1, 3]])


def test_reference_inactive(dtype):
    case = _reference_case(dtype, (1, 4))
    case['mass'][:] = [0, -1, np.nan, 2]
    case['valid'][0, 2] = False
    case['material'][:] = [-1, 8, 20, 0]
    case['heat'][:] = [np.nan, 8, np.inf, 7]
    with np.errstate(all='raise'):
        result = run(**case)
    np.testing.assert_array_equal(result.segment, [[-2, -2, -2, 1]])
    np.testing.assert_array_equal(result.particle_temperature, [[1, 1, 1, 2]])
    np.testing.assert_array_equal(result.external_heat, [7])
    for field in (result.initial_specific_enthalpy, result.specific_enthalpy, result.initial_energy,
                  result.particle_heat, result.particle_energy):
        np.testing.assert_array_equal(field[:, :3], 0)


@pytest.mark.parametrize(('name', 'value'), [
    ('knot_temperature', 2), ('knot_temperature', -1), ('specific_heat', 0), ('specific_heat', -1),
    ('specific_heat', np.inf), ('reference_temperature', np.nan), ('material', -1), ('material', 2),
    ('temperature', np.nan), ('heat', np.inf), ('mass', np.nan),
])
def test_invalid_data(dtype, name, value):
    case = _reference_case(dtype)
    case[name].flat[2 if name in ('specific_heat', 'knot_temperature') else 0] = value
    with pytest.raises(ValueError):
        run(**case)


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as device

    launches = 0
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def launch(kernel, *args):
        nonlocal launches
        launches += 1
        assert kernel.reads == device.BINDING.reads and kernel.writes == numpy_ref.HeatCapacityCurve._fields
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.instructions['DMA'] == 18
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(launches)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def checked(case):
        expected = numpy_ref.run(**case)
        before = launches
        with monkeypatch.context() as guard:
            guard.delattr(numpy_ref, 'run')
            actual = device.run(**case)
        assert launches - before == (len(case['mass']) + 127) // 128
        assert actual._fields == expected._fields
        active = case['valid'] & (case['mass'] > 0)
        fixed = ~active | (case['heat'] == 0)
        np.testing.assert_array_equal(actual.particle_temperature[fixed], case['temperature'][fixed])
        scales = {'external_heat': abs(expected.particle_heat.astype(float)).sum(axis=1),
                  'particle_energy': abs(expected.initial_energy.astype(float)) + abs(expected.particle_heat),
                  'specific_enthalpy': abs(expected.initial_specific_enthalpy.astype(float)) + abs(np.divide(
                      expected.particle_heat, case['mass'], where=active, out=np.zeros_like(case['mass'])))}
        peak = 0.
        for name, got, want in zip(actual._fields, actual, expected, strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape
            if name in ('segment', 'particle_heat'):
                np.testing.assert_array_equal(got, want, err_msg=name)
                continue
            if got.shape == active.shape and name != 'knot_enthalpy':
                np.testing.assert_array_equal(got[~active], want[~active])
            reference = want.astype(float)
            ratio = abs(got - reference) / (LIMIT * (1 + scales.get(name, abs(reference))))
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
            peak = max(peak, ratio[index])
        return actual

    return checked


def _kernel_case(nenv=1, particles=8):
    shape = nenv, particles
    return dict(mass=np.full(shape, 2, np.float32), temperature=np.ones(shape, np.float32),
                heat=np.zeros(shape, np.float32), material=np.zeros(shape, np.int32), valid=np.ones(shape, bool),
                knot_temperature=np.array([[0, 2, 4, 6], [-3, 0, 1, 5]], np.float32),
                specific_heat=np.array([[2, 4, 4, 2], [4, 2, 6, 3]], np.float32),
                reference_temperature=np.array([1, -4], np.float32), reference_enthalpy=np.array([8, -10], np.float32))


@pytest.mark.simulator
@pytest.mark.parametrize('heat,final,segment', [(-13, -2, -1), (-5, 0, 0), (-2.75, .5, 0), (0, 1, 0),
                                                (7, 2, 1), (15, 3, 1), (23, 4, 2), (30, 5, 2),
                                                (35, 6, 3), (43, 8, 3)])
def test_dynamic_target(advance, heat, final, segment):
    case = _kernel_case(particles=1)
    case['heat'].fill(heat)
    result = advance(case)
    np.testing.assert_array_equal(result.segment, [[segment]])
    np.testing.assert_array_equal(result.particle_temperature, [[final]])
    np.testing.assert_array_equal(result.particle_energy, [[16 + heat]])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_material_switch(advance, nenv):
    case = _kernel_case(nenv, 13)
    rng = np.random.default_rng(167 + nenv)
    shape = case['mass'].shape
    case['mass'][:] = rng.uniform(.5, 5, shape)
    case['temperature'][:] = rng.uniform(-4, 9, shape)
    case['heat'][:] = rng.uniform(-31, 35, shape)
    case['material'][:] = rng.integers(2, size=shape)
    case['valid'][:] = rng.random(shape) > .1
    result = advance(case)
    reference = numpy_ref.run(**case)
    boundaries = reference.knot_enthalpy[case['material']].astype(float)
    distance = abs(reference.specific_enthalpy[..., None] - boundaries)
    near = case['valid'] & (distance < LIMIT * (abs(boundaries) + 1)).any(axis=-1)
    assert near.mean() <= .01
    if nenv == 7:
        case['material'] ^= 1
        switched = advance(case)
        assert np.any(result.segment != switched.segment)


@pytest.mark.simulator
def test_round_trip(advance):
    case = _kernel_case()
    case['heat'][:] = [-13, -2.75, 7, 15, 23, 30, 35, 43]
    forward = advance(case)
    back = advance(dict(case, temperature=forward.particle_temperature, heat=-case['heat']))
    np.testing.assert_array_equal(back.particle_temperature, case['temperature'])
    np.testing.assert_array_equal(back.particle_energy, forward.initial_energy)


@pytest.mark.simulator
def test_kernel_inactive(advance):
    case = _kernel_case(7, 4)
    case['valid'][:, 2] = False
    case['mass'][:] = [0, -2, np.nan, 3]
    case['material'][:] = [-5, 7, 100, 1]
    case['heat'][:] = [np.nan, np.inf, -8, 5]
    result = advance(case)
    np.testing.assert_array_equal(result.segment[:, :3], -2)
    np.testing.assert_array_equal(result.external_heat, 5)


@pytest.mark.simulator
def test_large_datum(advance):
    case = _kernel_case(particles=3)
    case['reference_enthalpy'].fill(2**30)
    case['heat'][:] = [-5, 15, 35]
    np.testing.assert_array_equal(advance(case).particle_temperature, [[0, 3, 6]])


@pytest.mark.simulator
def test_constant_extension(advance):
    case = _kernel_case(7, 3)
    case['knot_temperature'] = np.array([[0, 4]], np.float32)
    case['specific_heat'] = np.array([[3, 3]], np.float32)
    case['reference_temperature'] = np.array([10], np.float32)
    case['reference_enthalpy'] = np.array([29], np.float32)
    case['mass'][:] = [.5, 2, 4]
    case['heat'][:] = [12, -12, 12]
    result = advance(case)
    np.testing.assert_array_equal(result.particle_temperature, np.tile([9, -1, 2], (7, 1)))
