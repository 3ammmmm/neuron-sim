"""Closed-form transfers and independent per-face moisture ledgers.

Run the same moisture ledgers through NKI and the lowered trn2 program.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_moisture_mass.reference import run
from neuron_sim.cloth.thermal.cloth_moisture_mass.reference import run as numpy_ref
from tests.support import compiled

FACES = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]])
PAIRS = np.array([[0, 1], [1, 2], [2, 3]])
FIXED = np.array([False, True, False, False, False, True, False])
GRAVITY = [2, -4, -8]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, reference):
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('pairs', [[[0, 1]], [[1, 0]], [[1, 0], [0, 1], [1, 0]]])
def test_two_faces(dtype, pairs):
    water = np.array([[3, 2], [0, 4], [1, 2]], dtype=dtype)
    result = run(FACES[:2], pairs, [1, 2], [1, 4], water, 8, 0, 0.5, 0.5, FIXED, GRAVITY)
    np.testing.assert_array_equal(result.exchange, [[-0.5, 0.5], [0.5, -0.5], [0, 0]])
    np.testing.assert_array_equal(result.water, [[2.5, 2.5], [0.5, 3.5], [1, 2]])
    np.testing.assert_array_equal(result.absorbed, 0)
    np.testing.assert_array_equal(result.released, 0)
    np.testing.assert_array_equal(water, [[3, 2], [0, 4], [1, 2]])


@pytest.mark.parametrize('start, flux, end', [(0, -3, 0), (4, 5, 4), (1, 12, 4), (2, -8, 0), (1, 3, 2.5), (3, -2, 2)])
def test_external(dtype, start, flux, end):
    water = np.array([[start]], dtype=dtype)
    result = run(FACES[:1], PAIRS[:0], 2, 3, water, 4, flux, 1, 0.25, FIXED, GRAVITY)
    np.testing.assert_array_equal(result.water, [[end]])
    np.testing.assert_array_equal(result.absorbed, [[max(end - start, 0)]])
    np.testing.assert_array_equal(result.released, [[max(start - end, 0)]])
    np.testing.assert_array_equal(result.wet_mass, [[3 + end]])
    np.testing.assert_array_equal(result.exchange, 0)


def test_competing_transfers(dtype):
    water = np.array([[0, 3, 1.5], [4, 0, 2]], dtype=dtype)
    result = run(FACES[:3], PAIRS[:2], 1, 1, water, [5, 3, 5], 0, 2, 1, FIXED, GRAVITY)
    np.testing.assert_array_equal(result.exchange, [[2, -3, 1], [-2, 3, -1]])
    np.testing.assert_array_equal(result.water, [[2, 0, 2.5], [2, 3, 1]])
    np.testing.assert_array_equal(result.water.sum(axis=1), water.sum(axis=1))


def test_exchange_before_flux(dtype):
    water = np.array([[4, 0], [0, 4]], dtype=dtype)
    result = run(FACES[:2], PAIRS[:1], 1, 2, water, 4, [2, -2], 0.25, 1, FIXED, GRAVITY)
    np.testing.assert_array_equal(result.exchange, [[-1, 1], [1, -1]])
    np.testing.assert_array_equal(result.absorbed, [[1, 0], [2, 0]])
    np.testing.assert_array_equal(result.released, [[0, 1], [0, 2]])
    np.testing.assert_array_equal(result.water, [[4, 0], [3, 1]])
    np.testing.assert_array_equal(result.wet_mass, [[6, 2], [5, 3]])


def test_invalid_and_isolated(dtype):
    water = np.array([[1, 2, 3, 1]], dtype=dtype)
    valid = [True, False, True, True]
    result = run(FACES, PAIRS, [1, 2, 0, 1], 1, water, 4, [1, 3, -1, -1], 1, 1, FIXED, GRAVITY, valid)
    np.testing.assert_array_equal(result.exchange, 0)
    np.testing.assert_array_equal(result.water, [[2, 2, 3, 0]])
    np.testing.assert_array_equal(result.absorbed, [[1, 0, 0, 0]])
    np.testing.assert_array_equal(result.released, [[0, 0, 0, 1]])
    np.testing.assert_array_equal(result.wet_mass, [[3, 0, 0, 1]])
    np.testing.assert_array_equal(result.mass, np.array([[1, 1, 1, 1/3, 1/3, 1/3, 0]], dtype=dtype))
    np.testing.assert_array_equal(result.inv_mass, [[1, 0, 1, 3, 3, 0, 0]])


def test_zero_step(dtype):
    water = np.array([[0, 2, 1, 3]], dtype=dtype)
    result = run(FACES, PAIRS, 1, 0, water, 3, 7, 2, 0, FIXED, GRAVITY)
    np.testing.assert_array_equal(result.water, water)
    for term in (result.exchange, result.absorbed, result.released):
        np.testing.assert_array_equal(term, 0)
    np.testing.assert_array_equal(result.inv_mass[:, [0, 1, 5, 6]], 0)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_frames(dtype, environments):
    rng = np.random.default_rng(19)
    area = np.array([1.2, 2.3, 0.9, 1.7], dtype=dtype)
    dry = np.array([1.1, 2.7, 1.3, 3.2], dtype=dtype)
    capacity = np.array([3.1, 2.4, 2.8, 3.6], dtype=dtype)
    fixed = rng.random((environments, 7)) < 0.35
    gravity = rng.uniform(-10, 3, (environments, 3)).astype(dtype)
    water = rng.uniform(0.7, 1.8, (environments, 4)).astype(dtype)
    reference = water.astype(np.float64)
    incidence = np.array([[int(node in face) for node in range(7)] for face in FACES])
    for _frame in range(4):
        flux = rng.uniform(-0.25, 0.25, water.shape).astype(dtype)
        result = run(FACES, PAIRS, area, dry, water, capacity, flux, 0.125, 0.25, fixed, gravity)
        for field in result:
            assert field.dtype == dtype
        exchange = np.zeros_like(reference)
        external = np.zeros_like(reference)
        for face, neighbors in enumerate(((1,), (0, 2), (1, 3), (2,))):
            for neighbor in neighbors:
                exchange[:, face] += (reference[:, neighbor] / area[neighbor] - reference[:, face] / area[face]) / 32
            external[:, face] = flux[:, face].astype(np.float64) * area[face] / 4
        assert np.all((reference + exchange > 0) & (reference + exchange < capacity))
        previous = reference
        reference = previous + exchange + external
        assert np.all((reference > 0) & (reference < capacity))
        wet = dry + reference
        mass = wet @ incidence / 3
        inverse = np.zeros_like(mass)
        mobile = ~fixed & (mass > 0)
        inverse[mobile] = 1 / mass[mobile]
        force = mass[..., None] * gravity[:, None]
        _check(result.exchange, exchange)
        _check(result.absorbed, external.clip(min=0))
        _check(result.released, (-external).clip(min=0))
        _check(result.water, reference)
        _check(result.water.sum(axis=1), (previous + external).sum(axis=1))
        _check(result.wet_mass, wet)
        _check(result.mass, mass)
        _check(result.inv_mass, inverse)
        _check(result.body_force, force)
        _check(result.fixed_load, np.where(fixed[..., None], force, 0))
        np.testing.assert_array_equal(result.inv_mass[~mobile], 0)
        np.testing.assert_array_equal(result.fixed_load[~fixed], 0)
        np.testing.assert_array_equal(result.fixed_load[fixed], result.body_force[fixed])
        water = result.water


CASES = ['duplicate', 'supply', 'space', 'both', 'mixed', 'saturation', 'invalid', 'zero', 'isolated', 'tail', 'frames']


def _case(case):
    count = {'duplicate': 1, 'tail': 129, 'frames': 129}.get(case, 7)
    rng = np.random.default_rng(119)
    inputs = dict(faces=FACES, adjacency=PAIRS, reference_area=[1., 1.5, 2., 0.75], dry_mass=[1., 2., 3., 1.],
                  water=rng.uniform(0.5, 2.5, (count, 4)).astype(np.float32), capacity=3.,
                  flux=rng.uniform(-0.5, 0.5, (count, 4)), conductance=0.25, dt=0.25,
                  fixed=rng.random((count, 7)) < 0.35, gravity=rng.uniform(-10., 3., (count, 3)), valid=True)
    if case == 'duplicate':
        inputs.update(adjacency=[[1, 0], [0, 1], [1, 0], [1, 1]], reference_area=1., dry_mass=3.,
                      water=np.array([[3, 1, 0, 0]], np.float32), flux=0., dt=1., fixed=FIXED, gravity=GRAVITY)
    elif case in ('supply', 'space'):
        inputs.update(adjacency=PAIRS[:2], reference_area=1., capacity=[5, 3, 5, 3], flux=0., conductance=2., dt=1.)
        inputs['water'][:] = [0, 3, 1.5, 0] if case == 'supply' else [4, 0, 2, 0]
    elif case == 'both':
        inputs.update(faces=np.array([[6, 2, 4], [2, 6, 3], [4, 2, 1], [6, 4, 0]]),
                      adjacency=[[3, 0], [0, 2], [1, 0]], reference_area=1., capacity=[3, 0.25, 3, 4],
                      flux=0., conductance=1., dt=1.)
        inputs['water'][:] = [3, 0, 0, 0]
    elif case == 'mixed':
        inputs.update(flux=[2, -2, 1, -1], reference_area=1., dt=1.)
        inputs['water'][:] = [3, 0, 3, 0]
    elif case == 'saturation':
        inputs.update(flux=[20, -20, -10, 30], capacity=[3, 4, 3, 5])
    elif case == 'invalid':
        valid = np.ones((count, 4), bool)
        valid[::2, 1] = False
        inputs.update(valid=valid, reference_area=[1, 2, 0, -1], dry_mass=[2, 1, 3, 4])
    elif case == 'zero':
        inputs.update(dt=0., dry_mass=0., fixed=FIXED)
        inputs['water'][:, 0] = 0.
    elif case == 'isolated':
        inputs.update(adjacency=PAIRS[:0], conductance=10., fixed=FIXED, gravity=GRAVITY)
    return inputs


def _compiled(inputs, folder):
    from neuron_sim.cloth.thermal.cloth_moisture_mass import kernel

    count, faces = inputs['water'].shape
    vertices = inputs['fixed'].shape[-1]
    program = kernel.build(faces=inputs['faces'], adjacency=inputs['adjacency'], vertices=vertices)
    data = SimpleNamespace(nenv=count)
    for name in program.reads:
        width = {'fixed': vertices, 'gravity': 3, 'dt': 1, 'conductance': 1}.get(name, faces)
        setattr(data, name, np.broadcast_to(inputs[name], (count, width)))
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = []
    for parts in zip(*batches, strict=True):
        field = np.concatenate(parts, axis=0)[:count, 0]
        fields.append(field[..., 0] if field.shape[-1] == 1 else field)
    return kernel.ClothMoistureMass(*fields)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_step(case, level, tmp_path):
    from neuron_sim.cloth.thermal.cloth_moisture_mass import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case)
    reference = inputs['water'].copy()
    for step in range(3 if case == 'frames' else 1):
        expected = numpy_ref(**{**inputs, 'water': reference})
        if level == 'nki':
            with simulator_only():
                actual = kernel.run(**inputs)
        else:
            actual = _compiled(inputs, tmp_path / str(step))
        assert actual._fields == expected._fields
        for value, target in zip(actual, expected, strict=True):
            assert value.dtype == np.float32
            _check(value, target)
        fixed = np.broadcast_to(inputs['fixed'], actual.mass.shape)
        np.testing.assert_array_equal(actual.inv_mass[fixed | (expected.mass == 0)], 0.)
        np.testing.assert_array_equal(actual.fixed_load[~fixed], 0.)
        np.testing.assert_array_equal(actual.fixed_load[fixed], actual.body_force[fixed])
        inactive = ~np.asarray(inputs['valid']) | (np.asarray(inputs['reference_area']) <= 0)
        inactive = np.broadcast_to(inactive, actual.water.shape)
        np.testing.assert_array_equal(actual.water[inactive], inputs['water'][inactive])
        for field in (actual.exchange, actual.absorbed, actual.released, actual.wet_mass):
            np.testing.assert_array_equal(field[inactive], 0.)
        if case == 'duplicate':
            _check(actual.exchange, [[-0.5, 0.5, 0, 0]])
            _check(actual.mass[:, 1:3], [[10 / 3, 13 / 3]])
        if case in ('supply', 'space'):
            _check(actual.exchange[0], [2, -3, 1, 0] if case == 'supply' else [-2, 3, -1, 0])
        if case == 'both':
            _check(actual.exchange[0], [-2.25, 0.25, 1, 1])
        inputs['water'], reference = actual.water, expected.water
        inputs['flux'] = -np.asarray(inputs['flux'])
