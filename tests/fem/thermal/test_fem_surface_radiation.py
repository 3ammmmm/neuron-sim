"""Analytic plane and independent simplex moments for boundary radiation.

Run identical radiation frames through NKI and the compiled trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_surface_radiation.reference import _integrate, fem_surface_radiation
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])
_PAIR = np.array([[3, 1, 0, 2], [2, 0, 4, 1]])
_FACES = np.array([[0, 1, 3], [0, 1, 4], [0, 2, 3], [0, 2, 4], [1, 2, 3], [1, 2, 4]])
_SIGMA = 5.670374419e-8


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1, ratio.max()


@pytest.mark.parametrize('ambient', [0, 300, 500])
@pytest.mark.parametrize('stretch', [0, 1, -3])
def test_uniform_plane(dtype, ambient, stretch):
    reference = np.array(_UNIT, dtype)
    current = reference[None].copy()
    current[0, 1, 0] = stretch
    state = np.full((1, 4), 300, dtype)
    result = fem_surface_radiation(reference, _TET, current, 240, state, .25,
                                   emissivity=[.75, 0, 0, 0], ambient=ambient, fixed=[True, False, False, False])
    heat = _SIGMA * .75 * abs(stretch) / 2 * .25 * (ambient**4 - 300**4)
    _reference_check(result.face_heat, [[heat, 0, 0, 0]])
    _reference_check(result.nodal_heat, [[heat / 3] * 3 + [0]])
    _reference_check(result.fixed_heat, [[-heat / 3, 0, 0, 0]])
    _reference_check(result.environment_heat, [-heat])
    _reference_check(result.boundary_heat, [2 * heat / 3])
    _reference_check(result.temperature, [[300, 300 + heat / 30, 300 + heat / 30, 300]])
    np.testing.assert_array_equal(result.temperature[:, [0, 3]], 300)
    np.testing.assert_array_equal(result.face_heat[:, 1:], 0)
    if heat == 0:
        np.testing.assert_array_equal(result.nodal_heat, 0)
        np.testing.assert_array_equal(result.temperature, state)


def test_hot_corner_and_isolated_node(dtype):
    reference = np.array([*_UNIT, [1, 1, 0]], dtype)
    tets = np.array([[0, 1, 2, 4], [3, 2, 1, 0]])
    state = np.array([[600, 0, 0, 200, 400]], dtype)
    result = fem_surface_radiation(reference, tets, reference[None], [0, 240], state, .125,
                                   emissivity=[1, 0, 0, 0], ambient=0, fixed=[False, True, False, False, False])
    np.testing.assert_array_equal(result.invalid_tets, [True, False])
    np.testing.assert_array_equal(result.nodal_capacity, [[10, 10, 10, 10, 0]])
    unit = _SIGMA * 600**4 * .125 / 210
    _reference_check(result.nodal_heat, [[-5 * unit, -unit, -unit, 0, 0]])
    _reference_check(result.environment_heat, [7 * unit])
    _reference_check(result.boundary_heat, [-6 * unit])
    np.testing.assert_array_equal(result.temperature[:, [1, 3, 4]], [[0, 200, 400]])


def _moments(local):
    """Multinomial expansion: mean(N_i T^4) has coefficient (alpha_i + 1)/105."""
    emitted = np.zeros_like(local)
    for first in range(5):
        for second in range(5 - first):
            powers = np.array([first, second, 4 - first - second])
            emitted += np.prod(local**powers, axis=-1, keepdims=True) * (powers + 1)
    return emitted / 105


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_simplex_moments(dtype, nenv):
    reference = np.array([*_UNIT, [0, 0, -2]], dtype)
    rng = np.random.default_rng(42017)
    current = (reference + rng.uniform(-.15, .15, (nenv, 5, 3))).astype(dtype)
    state = rng.uniform(200, 600, (nenv, 5)).astype(dtype)
    ambient = rng.uniform(150, 650, (nenv, 6)).astype(dtype)
    emissivity = rng.uniform(0, 1, (nenv, 6)).astype(dtype)
    fixed = rng.random((nenv, 5)) < .3
    dt = rng.uniform(.001, .05, nenv).astype(dtype)
    for value in (current, state, fixed, dt, ambient, emissivity):
        value.setflags(write=False)
    result = fem_surface_radiation(reference, _PAIR, current, [240, 360], state, dt,
                                   emissivity=emissivity, ambient=ambient, fixed=fixed)
    np.testing.assert_array_equal(np.sort(result.faces, axis=1), _FACES)
    np.testing.assert_array_equal(result.invalid_tets, [False, False])
    assert all(field.dtype == dtype for field in result[2:])
    capacity = np.tile([40., 40., 40., 10., 30.], (nenv, 1))
    _reference_check(result.nodal_capacity, capacity)
    triangles = current.astype(float)[:, _FACES]
    edges = triangles[:, :, 1:] - triangles[:, :, :1]
    area = np.sqrt(np.linalg.det(edges @ edges.swapaxes(-1, -2))) / 2
    _reference_check(result.area, area)
    factor = _SIGMA * dt.astype(float)[:, None] * area * emissivity
    incoming = factor[..., None] * ambient.astype(float)[..., None]**4 / 3
    outgoing = factor[..., None] * _moments(state.astype(float)[:, _FACES])
    local = incoming - outgoing
    scale = incoming + outgoing
    _reference_check(result.face_heat, local.sum(-1), scale.sum(-1))
    incidence = np.eye(5)[_FACES]
    nodal = np.einsum('efc,fcn->en', local, incidence)
    magnitude = np.einsum('efc,fcn->en', scale, incidence)
    reaction = np.where(fixed, -nodal, 0)
    _reference_check(result.nodal_heat, nodal, magnitude)
    _reference_check(result.fixed_heat, reaction, np.where(fixed, magnitude, 0))
    _reference_check(result.environment_heat, -nodal.sum(1), magnitude.sum(1))
    _reference_check(result.boundary_heat, (nodal + reaction).sum(1), np.where(fixed, 0, magnitude).sum(1))
    _reference_check(result.temperature, state.astype(float) + (nodal + reaction) / capacity)
    np.testing.assert_array_equal(result.temperature[fixed], state[fixed])
    np.testing.assert_array_equal(result.fixed_heat[~fixed], 0)


def test_thermostat_and_zero_step(dtype):
    reference = np.array(_UNIT, dtype)
    state = np.array([[100, 200, 300, 400]] * 2, dtype)
    result = fem_surface_radiation(reference, _TET, np.stack([reference] * 2), 24, state, [0, 1],
                                   emissivity=1, ambient=0, fixed=[[False], [True]])
    np.testing.assert_array_equal(result.temperature, state)
    np.testing.assert_array_equal(result.boundary_heat, 0)
    np.testing.assert_array_equal(result.face_heat[0], 0)
    assert np.all(result.fixed_heat[1] > 0)
    np.testing.assert_array_equal(result.fixed_heat, -result.nodal_heat)


@pytest.mark.parametrize('tets', [np.empty((0, 4), int), np.array([[1, 1, 2, 3]])])
def test_no_boundary(dtype, tets):
    reference = np.array(_UNIT, dtype)
    state = np.array([[100, 200, 300, 400]], dtype)
    result = fem_surface_radiation(reference, tets, reference[None], 0, state, 1, emissivity=1, ambient=0)
    np.testing.assert_array_equal(result.invalid_tets, np.ones(len(tets), bool))
    assert result.faces.shape == (0, 3)
    np.testing.assert_array_equal(result.nodal_capacity, 0)
    np.testing.assert_array_equal(result.nodal_heat, 0)
    np.testing.assert_array_equal(result.temperature, state)


@pytest.mark.parametrize(('key', 'value'), [('ambient', -1), ('emissivity', 1.1), ('emissivity', -.1),
                                           ('dt', -1), ('heat_capacity', 0), ('ambient', np.nan)])
def test_invalid_inputs(dtype, key, value):
    reference = np.array(_UNIT, dtype)
    params = dict(heat_capacity=24, dt=1, ambient=300, emissivity=1)
    params[key] = value
    with pytest.raises(ValueError):
        fem_surface_radiation(reference, _TET, reference[None], temperature=np.ones((1, 4), dtype), **params)


UNIT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
TET = np.array([[3, 1, 0, 2]], np.int32)
PAIR = np.array([[3, 1, 0, 2], [2, 0, 4, 1], [2, 2, 1, 5]], np.int32)
MESH = np.vstack((UNIT, np.array([[.25, .5, -1.5], [4, 5, 6]], np.float32)))
SIGMA = 5.670374419e-8


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation
    from neuron_sim.runtime.conv import CAPACITY

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
    simulator = radiation.RadiationKernel.simulate_batch
    batches = []

    def execute(kernel, *args):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        folder = tmp_path / str(len(batches))
        batches.append(kernel.function)
        if request.param == 'nki':
            result = simulator(kernel, *args)
        else:
            folder.mkdir()
            neff, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        assert len(result) == 8
        for tile in result:
            assert tile.shape[:2] == (128, kernel.G) and tile.dtype == np.float32
        return result

    monkeypatch.setattr(radiation.RadiationKernel, 'simulate_batch', execute)
    return batches


def _kernel_check(name, actual, expected, scale=None):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    reference = expected.astype(np.float64)
    bound = 16 * np.finfo(np.float32).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = abs(actual - reference) / bound
    peak = ratio.max(initial=0.)
    assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))


def _compare(kernel, reference, tets, current, capacity, state, dt, *, ambient, emissivity, fixed=False, valid=True):
    actual = kernel.run(current, capacity, state, dt, ambient=ambient, emissivity=emissivity, fixed=fixed, valid=valid)
    effective = np.where(valid, np.asarray(emissivity, np.float32), 0)
    expected = fem_surface_radiation(reference, tets, current, capacity, state, dt, ambient=ambient,
                                     emissivity=effective, fixed=fixed)
    assert actual._fields == expected._fields
    for name in ('invalid_tets', 'faces'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    fixed = np.broadcast_to(fixed, state.shape)
    step = np.broadcast_to(np.asarray(dt, np.float32), (len(state),))
    factor = SIGMA * effective * expected.area * step[:, None]
    surroundings = np.broadcast_to(np.asarray(ambient, np.float32), expected.area.shape)
    terms = factor[..., None] * _integrate(state[:, expected.faces], surroundings)
    magnitude = np.zeros(state.shape, np.float64)
    np.add.at(magnitude, (np.arange(len(state))[:, None, None], expected.faces), abs(terms))
    scales = {'face_heat': abs(terms.astype(float)).sum(2), 'nodal_heat': magnitude,
              'fixed_heat': np.where(fixed, magnitude, 0),
              'environment_heat': abs(expected.face_heat.astype(float)).sum(1),
              'boundary_heat': abs((expected.nodal_heat + expected.fixed_heat).astype(float)).sum(1)}
    for name in expected._fields[2:]:
        _kernel_check(name, getattr(actual, name), getattr(expected, name), scales.get(name))
    silent = fixed | (expected.nodal_capacity == 0) | (expected.nodal_heat == 0)
    np.testing.assert_array_equal(actual.temperature[silent].view(np.uint32), state[silent].view(np.uint32))
    np.testing.assert_array_equal(actual.fixed_heat[~fixed], 0)
    np.testing.assert_array_equal(actual.fixed_heat[fixed], -actual.nodal_heat[fixed])
    np.testing.assert_array_equal(actual.face_heat[expected.face_heat == 0], 0)
    np.testing.assert_array_equal(actual.area[expected.area == 0], 0)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize(('stretch', 'ambient'), [(1, 0), (-3, 500), (0, 500), (2, 300)])
def test_plane(launch, stretch, ambient):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    kernel = radiation.build(UNIT, TET)
    current = UNIT[None].copy()
    current[0, 1, 0] = stretch
    state = np.full((1, 4), 300, np.float32)
    result = _compare(kernel, UNIT, TET, current, 240, state, .25, ambient=ambient, emissivity=[.75, 0, 0, 0],
                      fixed=[True, False, False, False])
    heat = SIGMA * .75 * abs(stretch) / 2 * .25 * (ambient**4 - 300**4)
    _kernel_check('plane', result.nodal_heat, np.array([[heat / 3] * 3 + [0]], np.float32))
    assert launch == [kernel.function]


@pytest.mark.simulator
def test_hot_vertex(launch):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    kernel = radiation.build(UNIT, TET)
    state = np.array([[480, 0, 0, 0]], np.float32)
    result = _compare(kernel, UNIT, TET, UNIT[None], 2400, state, .125, ambient=0, emissivity=[1, 0, 0, 0])
    coefficient = -SIGMA * .5 * .125 * 480**4
    _kernel_check('moment', result.nodal_heat, np.array([[coefficient / 21, coefficient / 105, coefficient / 105, 0]],
                                                        np.float32))
    assert len(launch) == 1


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared(launch, count):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    kernel = radiation.build(MESH, PAIR)
    rng = np.random.default_rng(142)
    current = MESH + rng.uniform(-.15, .15, (count, 6, 3)).astype(np.float32)
    current[2::5, 3] = current[2::5, 0]
    state = rng.uniform(240, 470, (count, 6)).astype(np.float32)
    dt = np.linspace(.01, .18, count, dtype=np.float32)
    dt[3::7] = 0
    capacity = rng.uniform(300, 1500, (count, 3)).astype(np.float32)
    capacity[:, 2] = 0
    fixed = rng.random(state.shape) < .25
    valid = rng.random(state.shape) > .2
    ambient = rng.uniform(180, 550, state.shape).astype(np.float32)
    emissivity = rng.random(state.shape, dtype=np.float32)
    result = _compare(kernel, MESH, PAIR, current, capacity, state, dt, ambient=ambient, emissivity=emissivity,
                      fixed=fixed, valid=valid)
    assert result.faces.shape == (6, 3)
    assert not (np.sort(result.faces, axis=1) == [0, 1, 2]).all(1).any()
    assert len(launch) == (count + 127) // 128


@pytest.mark.simulator
def test_runtime_switch(launch):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    kernel = radiation.build(UNIT, TET)
    current = np.tile(UNIT, (7, 1, 1))
    state = np.full((7, 4), 320, np.float32)
    current[:, 1] = current[:, 0]
    before = _compare(kernel, UNIT, TET, current, 240, state, .125, ambient=200, emissivity=1)
    current[:, 1, 0] = 2
    after = _compare(kernel, UNIT, TET, current, 480, state, .25, ambient=500, emissivity=.75,
                     valid=[True, False, False, False], fixed=True)
    assert np.all(before.face_heat[:, 0] == 0) and np.all(before.environment_heat > 0)
    assert np.all(after.face_heat[:, 0] > 0) and np.all(after.boundary_heat == 0)
    assert launch == [kernel.function] * 2


@pytest.mark.simulator
def test_no_exterior(launch):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    tets = np.array([[0, 1, 2, 2]], np.int32)
    kernel = radiation.build(UNIT, tets)
    state = np.array([[100, 200, 300, 400]], np.float32)
    result = _compare(kernel, UNIT, tets, UNIT[None], 0, state, 1, ambient=0, emissivity=1)
    assert result.faces.shape == (0, 3) and len(launch) == 1


@pytest.mark.simulator
def test_zero_step_and_insulation(launch):
    from neuron_sim.fem.thermal.fem_surface_radiation import kernel as radiation

    kernel = radiation.build(UNIT, TET)
    state = np.array([[-0., 200, 300, 400]] * 2, np.float32)
    result = _compare(kernel, UNIT, TET, np.tile(UNIT, (2, 1, 1)), 120, state, [0, .25], ambient=500,
                      emissivity=[[1], [0]])
    np.testing.assert_array_equal(result.nodal_heat, 0)
    assert len(launch) == 1
