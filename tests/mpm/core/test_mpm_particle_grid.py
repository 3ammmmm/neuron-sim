"""Independent nodal sums for the force-free particle-to-grid NumPy reference."""

import math

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_particle_grid import run

ORIGIN = (-2, 1, 4)
STEP = (0.5, 2, 1)
SHAPE = (4, 3, 5)
GRID = (ORIGIN, STEP, SHAPE)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def particles(dtype, coords, masses, velocities, valid=None):
    position = np.asarray(coords, dtype=dtype).reshape(1, -1, 3) * dtype(STEP) + dtype(ORIGIN)
    mass = np.asarray([masses], dtype=dtype)
    velocity = np.asarray(velocities, dtype=dtype).reshape(1, -1, 3)
    mask = np.ones_like(mass, dtype=bool) if valid is None else np.array([valid], dtype=bool)
    return position, mass, velocity, mask


def reference(position, mass, velocity, valid):
    grid_mass = np.zeros((len(mass), *SHAPE), dtype=np.float64)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=np.float64)
    for env, particle in np.ndindex(mass.shape):
        if not valid[env, particle]:
            continue
        point = position[env, particle].tolist()
        if any(not low <= value <= low + step * (size - 1)
               for value, low, step, size in zip(point, ORIGIN, STEP, SHAPE, strict=True)):
            continue
        for node in np.ndindex(SHAPE):
            weight = math.prod(max(0, 1 - abs(value - (low + index * step)) / step)
                               for value, low, index, step in zip(point, ORIGIN, node, STEP, strict=True))
            amount = float(mass[env, particle]) * weight
            grid_mass[env, *node] += amount
            for axis in range(3):
                momentum[env, *node, axis] += amount * float(velocity[env, particle, axis])
    return grid_mass, momentum


def check_nodes(actual, expected, dtype):
    for field, target in zip(actual, expected, strict=True):
        assert field.dtype == dtype
        np.testing.assert_array_equal(field, target)


def check_exact(inputs):
    _, mass, velocity, valid = inputs
    result = run(*inputs, *GRID)
    check_nodes(result, reference(*inputs), mass.dtype)
    total_mass = np.where(valid, mass, 0).sum(axis=1)
    total_momentum = np.where(valid[..., None], velocity, 0) * np.where(valid, mass, 0)[..., None]
    np.testing.assert_array_equal(result[0].sum(axis=(1, 2, 3)), total_mass)
    np.testing.assert_array_equal(result[1].sum(axis=(1, 2, 3)), total_momentum.sum(axis=1))
    return result


@pytest.mark.parametrize('coord', [(2, 1, 3), (0.25, 0.5, 0.75), (0, 0, 0), (3, 2, 4), (3, 1.5, 0.5)])
def test_node_interior_and_closed_boundary(dtype, coord):
    check_exact(particles(dtype, [coord], [8], [(1, -2, 3)]))


@pytest.mark.parametrize('axis,side', [(axis, side) for axis in range(3) for side in (-1, 1)])
def test_outside_is_not_clamped_or_wrapped(dtype, axis, side):
    outside = [1, 1, 1]
    outside[axis] = -0.25 if side < 0 else SHAPE[axis] - 0.75
    inputs = particles(dtype, [outside, (1, 1, 1)], [8, 2], [(3, 2, 1), (-1, 0, 2)])
    check_nodes(run(*inputs, *GRID), reference(*inputs), dtype)


def test_shared_nodes_across_cells_and_reorder(dtype):
    inputs = particles(dtype, [(0.75, 1.5, 2.25), (1.25, 1.5, 2.25), (0.5, 1.25, 2.5)],
                       [2, 3, 4], [(1, 2, 3), (-1, 4, 2), (3, 1, -2)])
    result = check_exact(inputs)
    reordered = check_exact(tuple(field[:, [2, 0, 1]] for field in inputs))
    check_nodes(reordered, result, dtype)


def test_opposite_momentum(dtype):
    inputs = particles(dtype, [(1.5, 0.5, 2.5)] * 2, [4, 4], [(1, -2, 3), (-1, 2, -3)])
    mass, momentum = check_exact(inputs)
    np.testing.assert_array_equal(mass[0, 1:3, :2, 2:4], 1)
    np.testing.assert_array_equal(momentum, 0)


def test_zero_velocity_and_invalid_slots(dtype):
    inputs = particles(dtype, [(1, 1, 1), (1, 1, 1), (np.nan, np.inf, -np.inf)],
                       [3, 7, np.nan], [(0, 0, 0), (1, 2, 3), (np.nan,) * 3], [True, False, False])
    with np.errstate(all='raise'):
        check_exact(inputs)


def test_empty(dtype):
    check_exact(particles(dtype, [], [], []))


def test_clear_then_redeposit(dtype):
    inputs = particles(dtype, [(2, 1, 1)], [4], [(1, -2, 3)])
    first = check_exact(inputs)
    cleared = check_exact((*inputs[:3], np.zeros_like(inputs[3])))
    check_nodes(first, reference(*inputs), dtype)
    check_exact(particles(dtype, [(1, 0, 2)], [2], [(2, 4, 1)]))
    for field in cleared:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_exact_batch_and_last_environment(dtype, nenv):
    inputs = particles(dtype, [(1.25, 0.5, 2.75), (1.75, 1.25, 3.5)], [2, 4], [(1, -1, 2), (2, 3, -1)])
    position, mass, velocity, valid = (field.repeat(nenv, axis=0) for field in inputs)
    mass[:, 0] += np.arange(nenv)
    valid[::3, 1] = False
    before = check_exact((position, mass, velocity, valid))
    position[-1, 0] = ORIGIN
    after = check_exact((position, mass, velocity, valid))
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
        assert not np.array_equal(old[-1], new[-1])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_random_interior_diagnostics(dtype, nenv, record_property):
    rng = np.random.default_rng(1001)
    size = (nenv, 5)
    coords = rng.uniform(0.125, np.array(SHAPE) - 1.125, size=(*size, 3))
    inputs = ((ORIGIN + coords * STEP).astype(dtype), rng.uniform(0.5, 2, size).astype(dtype),
              rng.normal(size=coords.shape).astype(dtype), np.ones(size, dtype=bool))
    actual = run(*inputs, *GRID)
    for name, field, target in zip(('mass', 'momentum'), actual, reference(*inputs), strict=True):
        assert field.dtype == dtype and field.shape == target.shape
        assert np.isfinite(field).all()
        record_property(name + '_max_abs_error', float(np.max(np.abs(field - target))))


@pytest.mark.parametrize('fault', ['overwrite', 'wrong_index'])
def test_reference_rejects_bad_scatter(dtype, fault):
    inputs = particles(dtype, [(2, 1, 3)] * 2, [2, 3], [(1, -1, 2), (3, 0, -1)])
    expected = reference(*inputs)
    if fault == 'overwrite':
        bad = reference(*(field[:, -1:] for field in inputs))
    else:
        bad = tuple(np.roll(field, 1, axis=1) for field in expected)
    with pytest.raises(AssertionError):
        check_nodes(tuple(field.astype(dtype) for field in bad), expected, dtype)
