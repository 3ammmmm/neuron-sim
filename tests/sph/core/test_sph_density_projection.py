"""Directed scalar recurrence and closed-form projection checks.

Compare every Jacobi round and the final particle state to the reference.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_density_projection.reference import sph_density_projection
from tests.support import compiled
from tests.support.chip_probe import resources


def _two(dtype, iterations=2):
    return dict(pos=np.array([[[0, 0, 0], [2, 0, 0]]], dtype),
                predicted_vel=np.array([[[1, 0, 0], [-1, 0, 0]]], dtype),
                mass=np.ones((1, 2), dtype), density=np.full((1, 2), 8, dtype), reference_density=8,
                valid=np.ones((1, 2), bool), fixed=np.zeros((1, 2), bool), pair=np.array([[[0, 1]]]),
                pair_valid=np.ones((1, 1), bool), grad_i=np.array([[[1, 0, 0]]], dtype),
                dt=dtype(0.5), iterations=iterations)


def _reference(pos, predicted_vel, mass, density, reference_density, valid, fixed,
               pair, pair_valid, grad_i, dt, iterations, min_neighbors=1):
    """Visit each particle's incident edges independently, including for velocity updates."""
    dtype = pos.dtype.type
    steps = np.broadcast_to(dt, (len(pos),))
    rest = np.broadcast_to(dtype(reference_density), mass.shape)
    mobile = valid & ~fixed
    velocity = predicted_vel.copy()
    position = pos.copy()
    divisor = np.zeros_like(mass)
    rates = np.zeros((len(pos), iterations + 1, mass.shape[1]), dtype)
    predictions = np.zeros_like(rates)
    errors = np.zeros_like(rates)
    increments = np.zeros_like(rates[:, :-1])
    for env, step in enumerate(steps):
        neighbors = [[] for particle in mass[env]]
        for slot in np.flatnonzero(pair_valid[env]):
            left, right = pair[env, slot]
            if valid[env, left] and valid[env, right]:
                neighbors[left].append((right, grad_i[env, slot]))
                neighbors[right].append((left, -grad_i[env, slot]))
        for center, edges in enumerate(neighbors):
            center_grad = [dtype(0)] * 3
            neighbor_term = dtype(0)
            for other, grad in edges:
                for axis in range(3):
                    center_grad[axis] += mass[env, other] * grad[axis]
                if mobile[env, other]:
                    neighbor_term += mass[env, other] * sum(component * component for component in grad)
            diagonal = sum(component * component for component in center_grad) + mass[env, center] * neighbor_term
            divisor[env, center] = (step * step) * diagonal
        for iteration in range(iterations + 1):
            for center, edges in enumerate(neighbors):
                if not valid[env, center]:
                    continue
                index = (env, iteration, center)
                for other, grad in edges:
                    speed = sum((velocity[env, center, axis] - velocity[env, other, axis]) * grad[axis]
                                for axis in range(3))
                    rates[index] += mass[env, other] * speed
                predictions[index] = density[env, center] + step * rates[index]
                errors[index] = max(dtype(0), predictions[index] - rest[env, center])
                if (iteration < iterations and mobile[env, center] and len(edges) >= min_neighbors
                        and divisor[env, center] > 0):
                    increments[index] = errors[index] / (2 * divisor[env, center])
            if iteration < iterations:
                pressure = increments[env, iteration]
                for center, edges in enumerate(neighbors):
                    if not mobile[env, center]:
                        continue
                    for axis in range(3):
                        correction = dtype(0)
                        for other, grad in edges:
                            factor = step * (pressure[center] + pressure[other])
                            correction -= mass[env, other] * (factor * grad[axis])
                        velocity[env, center, axis] += correction
        for center in np.flatnonzero(mobile[env]):
            position[env, center] += step * velocity[env, center]
    return dict(denominator=divisor, density_rate=rates, predicted_density=predictions,
                constraint=errors, pressure_delta=increments, vel=velocity, pos=position)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [1, 2, 5])
def test_compression_stops_after_one_update(dtype, iterations):
    data = _two(dtype, iterations)
    result = sph_density_projection(**data)
    assert_array_equal(result['denominator'], [[0.5, 0.5]])
    assert_array_equal(result['density_rate'][0, 0], [2, 2])
    assert_array_equal(result['predicted_density'][0, 0], [9, 9])
    assert_array_equal(result['pressure_delta'][0, 0], [1, 1])
    assert_array_equal(result['pressure_delta'][:, 1:], 0)
    assert_array_equal(result['predicted_density'][:, 1:], 8)
    assert_array_equal(result['vel'], 0)
    assert_array_equal(result['pos'], [[[0, 0, 0], [2, 0, 0]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [0, 1, 3])
def test_expansion_or_uniform_flow(dtype, speed):
    data = _two(dtype)
    data['predicted_vel'][0] = [[1, 2, -1], [1 + speed, 2, -1]]
    result = sph_density_projection(**data)
    assert_array_equal(result['density_rate'], -speed)
    assert_array_equal(result['predicted_density'], 8 - speed / 2)
    assert_array_equal(result['constraint'], 0)
    assert_array_equal(result['pressure_delta'], 0)
    assert_array_equal(result['vel'], data['predicted_vel'])
    assert_array_equal(result['pos'], data['pos'] + data['predicted_vel'] / 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_wall_geometric_decay(dtype):
    data = _two(dtype, 3)
    data['fixed'][0, 1] = True
    result = sph_density_projection(**data)
    assert_array_equal(result['denominator'][0, 0], 0.25)
    assert_array_equal(result['pressure_delta'][0, :, 0], [2, 1, 0.5])
    assert_array_equal(result['pressure_delta'][0, :, 1], 0)
    assert_array_equal(result['predicted_density'][0, :, 0], [9, 8.5, 8.25, 8.125])
    assert_array_equal(result['vel'][0, :, 0], [-0.75, -1])
    assert_array_equal(result['pos'][0, :, 0], [-0.375, 2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unequal_mass_one_sided_pressure(dtype):
    data = _two(dtype, 1)
    data['mass'][0, 1] = 3
    data['reference_density'] = [[8, 10]]
    result = sph_density_projection(**data)
    assert_array_equal(result['denominator'], [[3, 1]])
    assert_array_equal(result['pressure_delta'], [[[0.5, 0]]])
    assert_array_equal(result['vel'][0, :, 0], [0.25, -0.75])
    assert_array_equal((data['mass'][..., None] * result['vel']).sum(axis=1), [[-2, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['empty', 'padding', 'zero_gradient', 'zero_dt', 'too_few', 'fixed'])
def test_unsolvable_overdensity(dtype, case):
    data = _two(dtype)
    data['density'] += 4
    if case == 'empty':
        for key in ('pair', 'grad_i', 'pair_valid'):
            data[key] = data[key][:, :0]
    elif case == 'padding':
        data['pair_valid'][:] = False
        data['pair'][:] = [-1, 99]
        data['grad_i'][:] = np.nan
    elif case == 'zero_gradient':
        data['grad_i'][:] = 0
    elif case == 'zero_dt':
        data['dt'] = dtype(0)
    elif case == 'too_few':
        data['min_neighbors'] = 2
    else:
        data['fixed'][:] = True
    with np.errstate(all='raise'):
        result = sph_density_projection(**data)
    if case not in ('too_few', 'fixed'):
        assert_array_equal(result['denominator'], 0)
    assert np.all(result['constraint'] > 0)
    assert_array_equal(result['pressure_delta'], 0)
    assert_array_equal(result['vel'], data['predicted_vel'])
    expected = data['pos'] if case == 'fixed' else data['pos'] + data['dt'] * data['predicted_vel']
    assert_array_equal(result['pos'], expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('nenv', 'iterations', 'minimum'), [(1, 0, 1), (1, 1, 1), (7, 2, 2), (129, 5, 1)])
def test_shared_neighbors(dtype, nenv, iterations, minimum):
    rng = np.random.default_rng(1300)
    shape = (nenv, 5)
    edges = np.array([[1, 0], [0, 2], [3, 0], [2, 1], [2, 3], [4, 1]])
    data = dict(pos=rng.normal(size=(*shape, 3)).astype(dtype),
                predicted_vel=rng.normal(size=(*shape, 3)).astype(dtype),
                mass=rng.uniform(0.5, 3, shape).astype(dtype), density=rng.uniform(7, 11, shape).astype(dtype),
                reference_density=rng.uniform(8, 9, shape).astype(dtype), valid=np.ones(shape, bool),
                fixed=np.zeros(shape, bool), pair=np.tile(edges, (nenv, 1, 1)),
                pair_valid=np.ones((nenv, len(edges)), bool),
                grad_i=rng.normal(size=(nenv, len(edges), 3)).astype(dtype),
                dt=rng.uniform(0.05, 0.5, nenv).astype(dtype), iterations=iterations, min_neighbors=minimum)
    data['fixed'][1::3, 2] = True
    data['valid'][2::3, 1] = False
    data['pair_valid'][::2, -1] = False
    expected = _reference(**data)
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = sph_density_projection(**data)
    for key, value in expected.items():
        assert_array_equal(result[key], value, strict=True, err_msg=key)
    for key, value in original.items():
        assert_array_equal(data[key], value, strict=True)


CASES = [
    ('compression', 1, 1), ('mixed', 7, 2), ('wall', 1, 5), ('star', 129, 3),
    ('threshold', 7, 2), ('isolated', 7, 2), ('zero_step', 7, 2), ('zero_gradient', 1, 1),
    ('no_rounds', 7, 0), ('invalid_mass', 7, 2), ('padding', 129, 2), ('nonfinite', 7, 1),
    ('unequal', 7, 3), ('cancel', 1, 2), ('chain', 7, 2),
]


@pytest.fixture(params=CASES, ids=[case[0] for case in CASES])
def inputs(request):
    case, nenv, rounds = request.param
    if case == 'chain':
        edges = [[0, 1], [2, 1], [2, 3], [4, 3]]
    elif case in ('star', 'threshold', 'padding', 'cancel', 'invalid_mass'):
        edges = [[0, 1], [2, 0], [0, 3]]
    else:
        edges = [[0, 1]]
    particles = len(edges) + 1
    shape = (nenv, particles)
    rng = np.random.default_rng(113)
    pos = rng.uniform(-2, 2, (*shape, 3)).astype(np.float32)
    velocity = np.zeros_like(pos)
    velocity[:, :2, 0] = [1, -1]
    mass = np.ones(shape, np.float32)
    density = np.full(shape, 8., np.float32)
    valid = np.ones(shape, bool)
    fixed = np.zeros(shape, bool)
    pair = np.tile(np.array(edges, np.int32), (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    grad = np.zeros((*enabled.shape, 3), np.float32)
    grad[:, :, 0] = 1
    dt = np.full(nenv, .5, np.float32)
    rest = np.float32(8)
    if case == 'mixed':
        velocity[1::2] *= -1
        velocity[-1] = 0
    elif case == 'wall':
        fixed[:, 1] = True
    elif case in ('star', 'threshold', 'padding'):
        velocity[:] = rng.uniform(-1, 1, velocity.shape)
        mass[:] = rng.uniform(.75, 2, shape)
        grad[:, 1:] = [[.25, -.5, 1.], [-.5, 1., .5]]
        density[:, 0] += 1.5
        pair[1::2, 0] = [1, 0]
        fixed[::3, 3] = True
        dt[1::3] = .375
        if case == 'padding':
            enabled[:-1, 1] = False
            pair[:-1, 1] = [-17, 999]
            grad[:-1, 1] = [np.nan, np.inf, -np.inf]
            valid[1::2, 3] = False
            velocity[1::2, 3] = np.nan
            density[-1, 3] += 2
    elif case == 'isolated':
        enabled[:] = False
        density += 2
    elif case == 'zero_step':
        dt[:] = 0
        density += 1
    elif case == 'zero_gradient':
        grad[:] = 0
        density += 1
    elif case == 'invalid_mass':
        mass[:, 1] = [0, -1, np.nan, np.inf, -np.inf, 0, -2]
        density[:, 1] = np.nan
        velocity[:, 1] = np.inf
        fixed[:, 2] = True
    elif case == 'nonfinite':
        pos[1, 0] = [np.inf, np.nan, -np.inf]
        density[3, 1] = np.nan
        fixed[4, 1] = True
        pos[4, 1] = -np.inf
    elif case == 'unequal':
        mass[:, 1] = np.arange(2, 9)
        density[:, 1] = 3
        velocity[:, 1, 2] = .75
        grad[:, 0] = [.75, .5, -.25]
    elif case == 'cancel':
        fixed[:, 1:] = True
        enabled[:, 2] = False
        density[:, 0] += 1
    elif case == 'chain':
        rest = rng.uniform(7, 9, shape).astype(np.float32)
        pair[1::2] = 4 - pair[1::2]
        grad[:] = rng.uniform(-1, 1, grad.shape)
        fixed[::2, 2] = True
        enabled[1::2, 2] = False
    return dict(pos=pos, predicted_vel=velocity, mass=mass, density=density, reference_density=rest,
                valid=valid, fixed=fixed, pair=pair, pair_valid=enabled, grad_i=grad, dt=dt, iterations=rounds,
                min_neighbors=2 if case == 'threshold' else 1)


def _check(inputs, expected, actual):
    assert actual.keys() == expected.keys()
    worst = (-1., None, None)
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        if not reference.size:
            continue
        ratio = np.zeros(reference.shape, np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - target) / (np.abs(target) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        if ratio[index] > worst[0]:
            worst = (float(ratio[index]), name, index)
    assert worst[0] <= 16 * np.finfo(np.float32).eps, worst
    mass = inputs['mass']
    stationary = inputs['fixed'] | ~inputs['valid'] | ~np.isfinite(mass) | (mass <= 0)
    no_change = (expected['vel'] == inputs['predicted_vel']).all(axis=2)
    for name in ('vel', 'pos'):
        exact = stationary | no_change | (inputs['dt'][:, None] == 0)
        np.testing.assert_array_equal(actual[name][exact].view(np.uint32), expected[name][exact].view(np.uint32))
    for name in ('pressure_delta', 'denominator'):
        zeros = expected[name] == 0
        np.testing.assert_array_equal(actual[name][zeros].view(np.uint32), expected[name][zeros].view(np.uint32))


@pytest.mark.simulator
def test_level1(inputs):
    import nki

    from neuron_sim.sph.core.sph_density_projection import kernel as projection
    from tests.support.kernel_contract_checks import simulator_only

    expected = sph_density_projection(**inputs)
    with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = projection.run(**inputs)
    assert simulate.call_count == (len(inputs['pos']) + 127) // 128
    _check(inputs, expected, actual)


@pytest.mark.compiled
def test_level2(inputs, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_density_projection import kernel as projection

    expected = sph_density_projection(**inputs)
    compiler = compiled.fresh()
    nenv, particles = inputs['mass'].shape
    kernel = projection.build(particles, inputs['pair'].shape[1], inputs['iterations'],
                              min_neighbors=inputs['min_neighbors'])
    data = SimpleNamespace(nenv=nenv, **inputs)
    data.reference_density = np.broadcast_to(data.reference_density, data.mass.shape)
    actual = {name: np.empty_like(value) for name, value in expected.items()}
    for batch, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        for name, value in zip(kernel.writes, outputs, strict=True):
            chunk = actual[name][batch * 128:(batch + 1) * 128]
            assert value.dtype == np.float32
            if chunk.size:
                chunk[:] = value.reshape(128, *chunk.shape[1:])[:len(chunk)]
            else:
                assert name == 'pressure_delta' and not value.any()
    _check(inputs, expected, actual)
