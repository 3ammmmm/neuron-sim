"""Independent calorimetry and linear tetrahedron balances, then differential checks for both physical execution
paths.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_phase_enthalpy.reference import fem_phase_enthalpy
from neuron_sim.fem.thermal.fem_phase_enthalpy.reference import fem_phase_enthalpy as numpy_ref
from tests.support import compiled as compiled_support

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


def _step(dtype, **kwargs):
    options = dict(solid_capacity=48, liquid_capacity=96, latent_heat=144, solidus=2, liquidus=4,
                   solid_conductivity=0, liquid_conductivity=0, dt=.25)
    return fem_phase_enthalpy(np.array(_UNIT, dtype), _TET, **(options | kwargs))


@pytest.mark.parametrize('path', [
    [(-1, 0, -2), (2, 0, 4), (2.5, .25, 7), (3, .5, 10), (4, 1, 16), (6, 1, 24)],
    [(7, 1, 28), (-3, 0, -6), (5, 1, 20)],
    [(3.5, .75, 13), (1, 0, 2), (4.5, 1, 18), (2.5, .25, 7)],
])
def test_calorimetry_cycles(dtype, path):
    current = np.full((1, 4), path[0][2], dtype)
    for temp, fraction, energy in (path + path[::-1]) * 3:
        delta = energy - current[0, 0].item()
        result = _step(dtype, enthalpy=current, external_heat=delta)
        np.testing.assert_array_equal(result.enthalpy, energy)
        np.testing.assert_array_equal(result.temperature, temp)
        np.testing.assert_array_equal(result.liquid_fraction, fraction)
        np.testing.assert_array_equal(result.net_heat, 4 * delta)
        np.testing.assert_array_equal(result.enthalpy - current, delta)
        current = result.enthalpy


@pytest.mark.parametrize('latent,end,energy,phase', [
    (144, 4, [-4, 4, 10, 20], [0, 0, .5, 1]),
    (0, 4, [-4, 4, 7, 14], [0, 0, .5, 1]),
    (144, 2, [-4, 5.5, 14, 22], [0, .25, 1, 1]),
    (0, 2, [-4, 4, 8, 16], [0, 0, 1, 1]),
])
def test_round_trip(dtype, latent, end, energy, phase):
    temperature = np.array([[-2, 2, 3, 5]], dtype)
    options = dict(latent_heat=latent, liquidus=end)
    forward = _step(dtype, temperature=temperature, plateau_fraction=.25, **options)
    np.testing.assert_array_equal(forward.enthalpy, [energy])
    np.testing.assert_array_equal(forward.initial_fraction, [phase])
    backward = _step(dtype, enthalpy=forward.enthalpy, **options)
    np.testing.assert_array_equal(backward.temperature, temperature)
    np.testing.assert_array_equal(backward.liquid_fraction, [phase])


def test_isothermal_melting_and_freezing(dtype):
    initial = np.array([[4, 10, 7, 7]], dtype)
    result = _step(dtype, enthalpy=initial, liquidus=2, external_heat=[3, -3, 5, -5])
    np.testing.assert_array_equal(result.temperature, [[2, 2, 2.5, 1]])
    np.testing.assert_array_equal(result.liquid_fraction, [[.5, .5, 1, 0]])
    np.testing.assert_array_equal(result.net_heat, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_materials_and_feedback(dtype, nenv):
    reference = np.array([*_UNIT, [0, 0, -2]], dtype)
    tets = np.array([[3, 1, 0, 2], [2, 0, 4, 1]])
    rng = np.random.default_rng(44017)
    temp = rng.uniform(2.3, 3.7, (nenv, 5)).astype(dtype)
    source = rng.uniform(-.2, .2, temp.shape).astype(dtype)
    dt = rng.uniform(.01, .05, nenv).astype(dtype)
    material = ([48, 24], [96, 72], [144, 36], 2, 4, [3, 6], [9, 12], dt)
    result = fem_phase_enthalpy(reference, tets, *material, temperature=temp, external_heat=source)
    assert all(value.dtype == dtype for value in result[2:])
    np.testing.assert_array_equal(result.invalid_tets, [False, False])
    initial = temp.astype(float)
    slope = np.array([11.5, 11.5, 11.5, 6, 5.5])
    energy = [8, 8, 8, 4, 4] + (initial - 2) * slope
    _check(result.initial_enthalpy, energy)

    def powers(values, magnitude=False):
        def difference(nodes):
            if magnitude:
                return abs(values[:, nodes]) + abs(values[:, :1])
            return values[:, nodes] - values[:, :1]

        first = difference([1, 2, 3])
        second = difference([1, 2, 4]) * [1, 1, .25]
        left = 3 + 3 * (values[:, :4].mean(axis=1) - 2)
        right = 6 + 3 * (values[:, [0, 1, 2, 4]].mean(axis=1) - 2)
        first *= -left[:, None] / 6
        second *= -right[:, None] / 3
        return np.stack((np.column_stack((first[:, 2], first[:, 0], -first.sum(axis=1), first[:, 1])),
                         np.column_stack((second[:, 1], -second.sum(axis=1), second[:, 2], second[:, 0]))), axis=1)

    power = powers(initial)
    _check(result.element_power, power, abs(powers(initial, magnitude=True)))
    heat = source.astype(float)
    for index, nodes in enumerate(tets):
        heat[:, nodes] += dt[:, None] * power[:, index]
    final = initial + heat / slope
    fraction = (final - 2) / 2
    centroid = fraction[:, tets].mean(axis=2)
    _check(result.nodal_heat, heat)
    _check(result.enthalpy, energy + heat)
    _check(result.temperature, final)
    _check(result.liquid_fraction, fraction)
    _check(result.element_fraction, centroid)
    _check(result.conductivity, [3, 6] + 6 * centroid)
    _check(result.heat_capacity, [48, 24] + 48 * centroid)
    _check(result.net_heat, source.astype(float).sum(axis=1))
    _check((result.enthalpy - result.initial_enthalpy).sum(axis=1), source.astype(float).sum(axis=1),
           (abs(energy + heat) + abs(energy)).sum(axis=1))
    following = fem_phase_enthalpy(reference, tets, *material, enthalpy=result.enthalpy)
    _check(following.element_power, powers(final), abs(powers(final, magnitude=True)))
    np.testing.assert_array_equal(following.net_heat, 0)


def test_clip_before_centroid(dtype):
    result = _step(dtype, temperature=np.array([[-12, 2.5, 4, 5]], dtype),
                   solid_conductivity=2, liquid_conductivity=10, dt=0)
    np.testing.assert_array_equal(result.liquid_fraction, [[0, .25, 1, 1]])
    np.testing.assert_array_equal(result.element_fraction, .5625)
    np.testing.assert_array_equal(result.conductivity, 6.5)
    np.testing.assert_array_equal(result.heat_capacity, 75)


@pytest.mark.parametrize('temp', [-2, 3, 8])
def test_uniform_insulated(dtype, temp):
    initial = np.full((7, 4), temp, dtype)
    result = _step(dtype, temperature=initial, solid_conductivity=7, liquid_conductivity=11)
    np.testing.assert_array_equal(result.temperature, initial)
    for value in (result.element_power, result.face_power, result.nodal_heat, result.fixed_heat, result.net_heat):
        np.testing.assert_array_equal(value, 0)


def test_face_flux_convection_and_fixed_heat(dtype):
    initial = np.array([[2, 3, 4, 5]], dtype)
    result = _step(dtype, temperature=initial, heat_flux=[24, 0, 0, 0], convection=[24, 0, 0, 0],
                   ambient=4, external_heat=[-1, 0, 0, -4], fixed=[True, False, False, True])
    np.testing.assert_array_equal(np.sort(result.faces[0]), [0, 1, 2])
    np.testing.assert_array_equal(result.face_power, [[24, 0, 0, 0]])
    np.testing.assert_array_equal(result.nodal_heat, [[1.25, 2, 1.75, -4]])
    np.testing.assert_array_equal(result.fixed_heat, [[-1.25, 0, 0, 4]])
    np.testing.assert_array_equal(result.net_heat, [3.75])
    np.testing.assert_array_equal(result.enthalpy, [[4, 12, 17.75, 20]])
    np.testing.assert_array_equal(result.temperature[:, [0, 3]], initial[:, [0, 3]])
    _check(result.temperature, [[2, 10 / 3, 4.4375, 5]])


def test_conductive_thermostat(dtype):
    energy = np.array([[24, 2, 2, 2]], dtype)
    for expected_heat, expected_energy in [(15, 7), (10.5, 10.5)]:
        result = _step(dtype, enthalpy=energy, solid_conductivity=6, liquid_conductivity=6,
                       fixed=[True, False, False, False], dt=1)
        np.testing.assert_array_equal(result.fixed_heat, [[expected_heat, 0, 0, 0]])
        np.testing.assert_array_equal(result.net_heat, [expected_heat])
        np.testing.assert_array_equal(result.enthalpy, [[24, expected_energy, expected_energy, expected_energy]])
        np.testing.assert_array_equal(result.temperature[:, 0], 6)
        np.testing.assert_array_equal((result.enthalpy - energy).sum(), expected_heat)
        energy = result.enthalpy


def test_degenerate_and_isolated(dtype):
    reference = np.array([*_UNIT, [1, 1, 0]], dtype)
    result = fem_phase_enthalpy(reference, np.array([[0, 1, 2, 4], [1, 1, 2, 3]]), 1, 2, 3, 1, 2, 4, 5, 1,
                                enthalpy=np.full((1, 5), 7, dtype), external_heat=9, heat_flux=2)
    np.testing.assert_array_equal(result.invalid_tets, [True, True])
    np.testing.assert_array_equal(result.enthalpy, 7)
    for value in (result.net_heat, result.nodal_heat, result.temperature, result.element_fraction, result.conductivity):
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('bad', [dict(solid_capacity=0), dict(liquid_capacity=-1), dict(latent_heat=-1),
                                 dict(liquidus=1), dict(dt=-1), dict(external_heat=np.nan), dict(plateau_fraction=2)])
def test_invalid_inputs(dtype, bad):
    with pytest.raises(ValueError):
        _step(dtype, temperature=np.ones((1, 4), dtype), **bad)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .25, -2], [3, 2, 1]], np.float32)
TETS = np.array([[3, 1, 0, 2], [2, 0, 4, 1], [5, 2, 2, 3]], np.int32)


def _case(case):
    reference, tets = REFERENCE[:4], TETS[:1]
    options = dict(solid_capacity=48, liquid_capacity=96, latent_heat=144, solidus=2, liquidus=4,
                   solid_conductivity=0, liquid_conductivity=0, dt=.125)
    steps = [{}]
    state = dict(temperature=np.array([[-2, 2, 3, 4]], np.float32))
    if case == 'sensible':
        options.update(latent_heat=0, external_heat=[6, 3, 9, -7])
    elif case == 'jump':
        options.update(latent_heat=0, liquidus=2, plateau_fraction=.75, external_heat=[8, 0, -4, -16])
    elif case == 'plateau':
        state = dict(temperature=np.full((7, 4), 2, np.float32))
        options.update(liquidus=2, plateau_fraction=np.linspace(0, 1, 7)[:, None], external_heat=[3, -3, 8, -8])
    elif case == 'reverse':
        state = dict(enthalpy=np.array([[-2, 24, 4, 16]], np.float32))
        steps = [dict(external_heat=[26, -26, 12, -12]), dict(external_heat=[-26, 26, -12, 12])]
    elif case == 'thermostat':
        options.update(solid_conductivity=3, liquid_conductivity=9, fixed=[True, False, False, True],
                       heat_flux=[-1, 2, 0, 4], convection=[1, 0, .5, 2], ambient=[8, 2, -1, 0],
                       external_heat=[.5, 0, -.25, 1])
    elif case == 'isolated':
        reference, tets = REFERENCE, TETS
        state = dict(enthalpy=np.array([[0, 8, 14, 25, 2, 31]], np.float32))
        options.update(external_heat=3, solid_conductivity=2, liquid_conductivity=7, heat_flux=1)
    elif case == 'degenerate':
        reference, tets = REFERENCE, TETS[2:]
        state = dict(temperature=np.arange(6, dtype=np.float32)[None])
        options.update(external_heat=7, convection=3, heat_flux=-4)
    elif case in ('shared', 'history', 'tail'):
        reference, tets = REFERENCE[:5], TETS[:2]
        count = 129 if case == 'tail' else 7
        rng = np.random.default_rng(144)
        node, tet, face = (count, 5), (count, 2), (count, 6)
        state = dict(temperature=rng.uniform(-1, 6, node).astype(np.float32))
        options.update(solid_capacity=rng.uniform(24, 60, tet), liquid_capacity=rng.uniform(60, 96, tet),
                       latent_heat=rng.uniform(0, 144, tet), solid_conductivity=rng.uniform(.1, 2, tet),
                       liquid_conductivity=rng.uniform(2, 4, tet), solidus=rng.uniform(1, 2, node),
                       liquidus=rng.uniform(3, 4, node), heat_flux=rng.uniform(-2, 2, face),
                       convection=rng.uniform(0, 1, face), ambient=rng.uniform(-1, 6, face),
                       external_heat=rng.uniform(-1, 1, node), dt=rng.uniform(.01, .05, count),
                       fixed=rng.random(node) < .15)
        if case == 'history':
            steps.extend([dict(external_heat=3, ambient=6), dict(external_heat=-4, heat_flux=-1)])
    else:
        raise AssertionError(case)
    return reference, tets, options, state, steps


def _compare(actual, expected, fixed):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.invalid_tets, expected.invalid_tets, strict=True)
    np.testing.assert_array_equal(actual.faces, expected.faces, strict=True)
    peaks = {}
    for name in expected._fields[2:]:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        assert np.isfinite(value).all()
        error = abs(value.astype(float) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(ref.astype(float)) + 1))
        peaks[name] = (ratio.max(initial=0), error.max(initial=0))
        assert peaks[name][0] <= 1, (name, peaks[name], np.unravel_index(ratio.argmax(), ratio.shape))
    unchanged = np.broadcast_to(fixed, actual.enthalpy.shape) | (expected.nodal_heat == 0)
    for value, initial in ((actual.temperature, actual.initial_temperature),
                           (actual.enthalpy, actual.initial_enthalpy),
                           (actual.liquid_fraction, actual.initial_fraction)):
        np.testing.assert_array_equal(value[unchanged].view(np.uint32), initial[unchanged].view(np.uint32))
    assert np.all((actual.liquid_fraction >= 0) & (actual.liquid_fraction <= 1))


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['sensible', 'jump', 'plateau', 'reverse', 'thermostat', 'isolated',
                                  'degenerate', 'shared', 'history', 'tail'])
def test_step(case, backend, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_phase_enthalpy import kernel as phase
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, options, state, steps = _case(case)
    program = phase.build(reference, tets)
    assert 0 < program.sbuf_peak <= CAPACITY
    if backend == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.namespace()
        folders = []

        def compiled(*args):
            folder = tmp_path / str(len(folders))
            folder.mkdir()
            folders.append(folder)
            neff, result = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            return result

    expected_state = state
    for changes in steps:
        params = options | changes
        expected = numpy_ref(reference, tets, **params, **expected_state)
        if backend == 'nki':
            with simulator_only():
                actual = program.run(**params, **state)
        else:
            actual = program.evaluate(program.inputs(**params, **state), compiled)
        _compare(actual, expected, params.get('fixed', False))
        if case == 'reverse':
            np.testing.assert_array_equal(actual.liquid_fraction, (expected.enthalpy >= 16).astype(np.float32))
        if case == 'jump':
            np.testing.assert_array_equal(actual.initial_fraction, [[0, 0, 1, 1]])
        state = dict(enthalpy=actual.enthalpy)
        expected_state = dict(enthalpy=expected.enthalpy)
    if backend == 'trn2':
        assert len(folders) == len(steps) * ((len(expected.enthalpy) + 127) // 128)
