"""Scalar mass-center derivatives and closed-form unilateral projections, then the kernel.

The kernel cases check the same resident particle step in NKI and compiled trn2 simulation.
"""

from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_cluster_distance.reference import pbd_cluster_distance
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype, terms=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.all(ratio <= 1)


def _pair(dtype):
    position = np.array([[[0, 0, 0], [4, 0, 0]]], dtype)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                mass=np.ones((1, 2), dtype), membership=np.eye(2, dtype=bool)[None],
                fixed=np.zeros((1, 2), bool), valid=np.ones((1, 2), bool), lower=np.zeros((1, 1), dtype),
                upper=np.full((1, 1), 2, dtype), compliance=np.zeros((1, 1), dtype), iterations=3)


@pytest.mark.parametrize('lower,upper,multiplier', [(0, 2, -1), (6, 8, 1), (3, 5, 0), (4, 5, 0), (2, 4, 0)])
def test_travel(dtype, lower, upper, multiplier):
    data = _pair(dtype)
    data['lower'].fill(lower)
    data['upper'].fill(upper)
    result = pbd_cluster_distance(**data)
    np.testing.assert_array_equal(result.multiplier, [[multiplier]])
    np.testing.assert_array_equal(result.position[0, :, 0], [-multiplier, 4 + multiplier])
    np.testing.assert_array_equal(result.velocity[0, :, 0], [-2 * multiplier, 2 * multiplier])
    np.testing.assert_array_equal(result.distance, [[4 + 2 * multiplier]])


def test_release_by_second_pair(dtype):
    data = _pair(dtype)
    data['fixed'][0, 0] = True
    data.update(membership=data['membership'].repeat(2, axis=0), lower=np.zeros((1, 2), dtype),
                upper=np.array([[3, 0]], dtype), compliance=np.array([[0, 0.125]], dtype), iterations=1)
    first = pbd_cluster_distance(**data)
    np.testing.assert_array_equal(first.multiplier, [[-1, -2]])
    np.testing.assert_array_equal(first.position[0, :, 0], [0, 1])
    data['iterations'] = 2
    result = pbd_cluster_distance(**data)
    assert result.multiplier[0, 0] == 0
    _check(result.multiplier, [[0, -8 / 3]], dtype)
    _check(result.position[0, :, 0], [0, 4 / 3], dtype)
    _check(result.reaction_impulse[0, :, 0], [16 / 3, 0], dtype)


@pytest.mark.parametrize('mode', ['empty', 'invalid', 'same', 'coincident', 'fixed', 'zero_rounds', 'no_pairs'])
def test_no_projection(dtype, mode):
    data = _pair(dtype)
    data['lower'].fill(1)
    if mode == 'empty':
        data['membership'][0, 0] = False
    elif mode == 'invalid':
        data['valid'][0, 1] = False
        data['mass'][0, 1] = np.nan
        data['position'][0, 1] = np.nan
    elif mode == 'same':
        data['membership'].fill(True)
    elif mode == 'coincident':
        data['position'].fill(0.1)
        data['mass'][0, 1] = 3
    elif mode == 'fixed':
        data['fixed'].fill(True)
        data['velocity'].fill(1)
    elif mode == 'zero_rounds':
        data['iterations'] = 0
    else:
        data['membership'] = data['membership'][:0]
        for field in ('lower', 'upper', 'compliance'):
            data[field] = data[field][:, :0]
    result = pbd_cluster_distance(**data)
    np.testing.assert_array_equal(result.position, np.nan_to_num(data['position']))
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.reaction_impulse, 0)
    if mode != 'zero_rounds':
        np.testing.assert_array_equal(result.effective_inv_mass, 0)
    if mode in ('empty', 'invalid', 'same', 'coincident'):
        np.testing.assert_array_equal(result.gradient, 0)
        np.testing.assert_array_equal(result.distance, 0)
    if mode == 'empty':
        np.testing.assert_array_equal(result.center[0, 0], [[0, 0, 0], [4, 0, 0]])


def _scalar_geometry(points, mass, members, fixed):
    groups = [np.flatnonzero(row).tolist() for row in members]
    totals = [sum(mass[node] for node in group) for group in groups]
    centers = [[sum(mass[node] * points[node, axis] for node in group) / total for axis in range(3)]
               for group, total in zip(groups, totals, strict=True)]
    delta = [centers[1][axis] - centers[0][axis] for axis in range(3)]
    length = sqrt(sum(component**2 for component in delta))
    gradient = np.zeros_like(points)
    response = 0.0
    for node, axis in np.ndindex(points.shape):
        for side, sign in enumerate((-1, 1)):
            if node in groups[side]:
                gradient[node, axis] += sign * delta[axis] * mass[node] / (length * totals[side])
        if not fixed[node]:
            response += gradient[node, axis]**2 / mass[node]
    return centers, length, gradient, response


@pytest.mark.parametrize('iterations', [0, 1, 3])
def test_dynamic_overlap(dtype, iterations):
    count = 129
    rng = np.random.default_rng(43)
    position = rng.uniform(-0.5, 0.5, (count, 5, 3)).astype(dtype)
    position[:, 0, 0] -= 2
    position[:, 4, 0] += 2
    velocity = rng.uniform(-0.25, 0.25, position.shape).astype(dtype)
    acceleration = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    mass = rng.uniform(0.5, 2, (count, 5)).astype(dtype)
    fixed = np.zeros_like(mass, bool)
    fixed[::2, 0] = True
    valid = np.ones_like(fixed)
    valid[::4, 3] = False
    members = np.tile(np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], bool), (count, 1, 1, 1))
    members[1::2, 0, :, 1] = [False, True]
    lower = np.zeros((count, 1), dtype)
    upper = np.full_like(lower, 6)
    lower[::3] = 5
    upper[1::3] = 0.125
    compliance = rng.uniform(0.25, 0.75, lower.shape).astype(dtype)
    dt = 0.5
    result = pbd_cluster_distance(dt, position, velocity, acceleration, mass, members, fixed, valid,
                                  lower, upper, compliance, iterations)
    assert result.position[fixed].tobytes() == position[fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed | ~valid], 0)
    np.testing.assert_array_equal(result.position[~valid], 0)
    np.testing.assert_array_equal(result.reaction_impulse[~fixed], 0)
    np.testing.assert_array_equal(result.position[2::3], result.predicted_position[2::3])
    np.testing.assert_array_equal(result.multiplier[2::3], 0)
    expected = []
    for env in range(count):
        original = position[env].astype(float)
        masses = mass[env].astype(float)
        moving = valid[env] & ~fixed[env]
        active = members[env, 0] & valid[env]
        free = np.where(valid[env, :, None], original, 0)
        free[moving] += dt * (velocity[env, moving].astype(float) + dt * acceleration[env, moving].astype(float))
        _, length, derivative, response = _scalar_geometry(free, masses, active, fixed[env])
        limit = min(max(length, float(lower[env, 0])), float(upper[env, 0]))
        lam = (limit - length) / (response + float(compliance[env, 0]) / dt**2) if iterations else 0.0
        impulse = derivative * lam / dt
        final = free.copy()
        final[moving] += dt * impulse[moving] / masses[moving, None]
        speed = np.where(moving[:, None], (final - original) / dt, 0)
        centers, length, derivative, response = _scalar_geometry(final, masses, active, fixed[env])
        expected.append((free, final, speed, [centers], [length], [derivative], [response], [lam],
                         np.where(fixed[env, :, None], impulse, 0)))
    for actual, reference in zip(result, zip(*expected, strict=True), strict=True):
        _check(actual, reference, dtype)


def test_migration_and_impulse_balance(dtype):
    data = _pair(dtype)
    data.update(position=np.array([[[0, 0, 0], [2, 0, 0], [6, 0, 0]]], dtype),
                mass=np.array([[1, 2, 3]], dtype), membership=np.array([[[1, 1, 0], [0, 1, 1]]], bool),
                fixed=np.zeros((1, 3), bool), valid=np.ones((1, 3), bool), iterations=1)
    data['velocity'] = data['acceleration'] = np.zeros_like(data['position'])
    first = pbd_cluster_distance(**data)
    _check(first.distance, [[2]], dtype)
    _check(first.gradient[0, 0, :, 0], [-1 / 3, -4 / 15, 3 / 5], dtype)
    _check(first.effective_inv_mass, [[4 / 15]], dtype)
    data['position'] = first.position
    data['mass'][0, 1] = 1
    data['membership'][0, 1, 1] = False
    data['fixed'][0, 0] = True
    data['upper'].fill(1)
    second = pbd_cluster_distance(**data)
    _check(second.gradient[0, 0, :, 0], [-0.5, -0.5, 1], dtype)
    _check(second.distance, [[1]], dtype)
    assert second.position[0, 0].tobytes() == first.position[0, 0].tobytes()
    for result, masses, reference in ((first, [1, 2, 3], [8 / 3, 32 / 15, -24 / 5]),
                                      (second, [1, 1, 3], [136 / 35, 136 / 35, -272 / 35])):
        impulses = result.velocity[0] * np.array(masses, dtype)[:, None] + result.reaction_impulse[0]
        _check(impulses[:, 0], reference, dtype)
        _check(impulses.sum(axis=0), np.zeros(3), dtype, np.array([sum(map(abs, reference)), 0, 0]))


def _inputs(mode, count):
    position = np.zeros((count, 2, 3), np.float32)
    position[:, 1, 0] = 4
    mass = np.ones(position.shape[:2], np.float32)
    membership = np.eye(2, dtype=bool)[None]
    if mode in ('migration', 'overlap', 'prediction'):
        rng = np.random.default_rng(43)
        position = rng.uniform(-.5, .5, (count, 5, 3)).astype(np.float32)
        position[:, 0, 0] -= 2
        position[:, 4, 0] += 2
        mass = rng.uniform(.5, 2, (count, 5)).astype(np.float32)
        membership = np.tile(np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], bool), (count, 1, 1, 1))
        membership[1::2, 0, :, 1] = [False, True]
    if mode == 'release':
        membership = membership.repeat(2, axis=0)
    lower = np.zeros((count, membership.shape[-3]), np.float32)
    upper = np.full_like(lower, 2)
    fixed = np.zeros_like(mass, bool)
    valid = np.ones_like(fixed)
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    compliance = np.zeros_like(lower)
    if mode in ('migration', 'overlap', 'prediction'):
        velocity[:] = rng.uniform(-.25, .25, position.shape)
        acceleration[:] = rng.uniform(-.5, .5, position.shape)
        fixed[::2, 0] = True
        valid[::4, 3] = False
        compliance[:] = rng.uniform(.25, .75, lower.shape)
        lower[::3] = 5
        upper[:] = 6
        upper[1::3] = .125
    elif mode == 'release':
        fixed[:, 0] = True
        upper[:] = [3, 0]
        compliance[:, 1] = .125
    elif mode == 'switch':
        lower[::3] = 6
        upper[::3] = 8
        upper[2::3] = 5
    elif mode == 'empty':
        membership[0, 0] = False
    elif mode == 'invalid':
        valid[:, 0] = False
        mass[:, 0] = np.nan
        position[:, 0] = np.nan
        fixed[:, 0] = True
    elif mode == 'coincident':
        position[:, 0] = position[:, 1]
        lower[:] = 1
    elif mode == 'identical':
        membership.fill(True)
        lower[:] = 1
    elif mode == 'supported':
        fixed.fill(True)
    elif mode == 'anchor':
        fixed[:, 0] = True
        position[:, 0, 1] = -0.
        velocity[:, 0] = 5
        compliance[:] = .125
    return dict(timestep=.5, position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                membership=membership, fixed=fixed, valid=valid, lower=lower, upper=upper, compliance=compliance)


def _compare(kernel, inputs, iterations, compiler, tmp_path):
    reference = pbd_cluster_distance(**inputs, iterations=iterations)
    count, particles = inputs['mass'].shape
    data = SimpleNamespace(nenv=count, **inputs)
    data.timestep = np.full(count, data.timestep, np.float32)
    data.membership = np.broadcast_to(data.membership, (*data.lower.shape, 2, particles))
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if compiler is None:
            result = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(index)
            folder.mkdir(parents=True)
            neff, result = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert (folder / 'sg00' / 'instruction_stats.txt').stat().st_size > 0
        batches.append(result)
    expected = (*reference, (reference.effective_inv_mass > 0).astype(np.int32))
    actual = {}
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        value = np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
        assert value.dtype == target.dtype and value.shape == target.shape
        actual[name] = value
        if name == 'solvable':
            np.testing.assert_array_equal(value, target)
            continue
        ratio = abs(value.astype(float) - target) / (16 * np.finfo(np.float32).eps * (abs(target.astype(float)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst])
    stationary = data.fixed | ~data.valid
    for name in ('position', 'velocity', 'predicted_position'):
        assert actual[name][stationary].tobytes() == getattr(reference, name)[stationary].tobytes()
    inactive = (reference.multiplier == 0).all(axis=1)
    for name in ('position', 'velocity', 'reaction_impulse', 'multiplier'):
        assert actual[name][inactive].tobytes() == getattr(reference, name)[inactive].tobytes()
    np.testing.assert_array_equal(actual['reaction_impulse'][~data.fixed], 0)
    return actual


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,count,iterations', [
    ('contract', 1, 1), ('switch', 7, 2), ('anchor', 1, 2), ('supported', 3, 1),
    ('empty', 1, 1), ('invalid', 7, 1), ('coincident', 1, 1), ('identical', 3, 1),
    ('prediction', 7, 0), ('migration', 7, 1), ('overlap', 129, 3), ('release', 1, 2),
])
def test_cluster(backend, mode, count, iterations, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_cluster_distance.kernel import build

    compiler = None
    if backend == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()['compile_trn2']
    inputs = _inputs(mode, count)
    kernel = build((inputs['mass'].shape[1], inputs['lower'].shape[1], iterations))
    assert kernel.sbuf_peak <= 212984
    result = _compare(kernel, inputs, iterations, compiler, tmp_path)
    if mode == 'migration':
        inputs['position'] = result['position']
        inputs['membership'][:, 0, :, 2] = [False, True]
        inputs['mass'][:, 1] *= 2
        inputs['lower'][:] = 0
        inputs['upper'][:] = .5
        changed = _compare(kernel, inputs, iterations, compiler, tmp_path / 'next')
        assert np.all(changed['multiplier'] < 0)
    elif mode == 'switch':
        np.testing.assert_array_equal(np.sign(result['multiplier'][:, 0]), [1, -1, 0, 1, -1, 0, 1])
    elif mode == 'release':
        assert result['multiplier'][0, 0] == 0
    elif mode == 'contract':
        np.testing.assert_array_equal(result['position'][0, :, 0], [1, 3])
