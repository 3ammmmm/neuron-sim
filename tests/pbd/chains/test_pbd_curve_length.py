"""Total-length differences, analytic chains and independent scalar XPBD steps, then both NKI execution levels
compared with the float32 total-length step.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_curve_length.reference import _curve_geometry, run
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    peak = ratio.max(initial=0)
    assert peak <= 1


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _length(points, path):
    return sum(math.dist(points[left], points[right]) for left, right in zip(path[:-1], path[1:], strict=True))


@pytest.mark.parametrize('path', [[0, 1, 2], [2, 0, 3, 1], [0, 1, 3, 2, 0], [0, 1, 3, 1, 2]])
def test_total_difference(dtype, path):
    points = np.array([[0, 0, 0], [.5, 0, 0], [2, 0, 0], [1, -.75, 1.25]], dtype)
    weights = np.array([0, 2, .5, 1], dtype)
    length, gradient, response = _curve_geometry(points[None], weights[None], np.array(path))
    _check(length, np.array([_length(points, path)]), dtype)
    difference = np.empty_like(points, dtype=float)
    step = 2.0**-17
    for index in np.ndindex(points.shape):
        offset = np.zeros_like(difference)
        offset[index] = step
        difference[index] = (_length(points + offset, path) - _length(points - offset, path)) / (2 * step)
    assert gradient.dtype == response.dtype == dtype
    np.testing.assert_allclose(gradient[0], difference, atol=2e-10, rtol=4 * np.finfo(dtype).eps)
    effective = np.sum(weights[:, None] * difference**2)
    np.testing.assert_allclose(response[0], effective, atol=2e-9, rtol=8 * np.finfo(dtype).eps)
    if dtype == np.float32:
        _check(gradient[0], difference, dtype)
        _check(response, np.array([effective]), dtype)


def _inputs(dtype, points, chains, closed, count=1):
    position = np.tile(np.array(points, dtype), (count, 1, 1))
    shape = (count, len(chains))
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], dtype), rest_length=np.zeros(shape, dtype),
                compliance=np.zeros(shape, dtype), chains=chains, closed=np.array(closed, bool),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones(shape, bool), iterations=1)


@pytest.mark.parametrize('target,expected,change', [(4, [0, 1, 4], 0), (3, [.5, 1, 3.5], -.5), (6, [-1, 1, 5], 1)])
def test_unequal_segments(dtype, target, expected, change):
    args = _inputs(dtype, [[0, 0, 0], [1, 0, 0], [4, 0, 0]], [[0, 1, 2]], [False])
    args['rest_length'][:] = target
    args['inv_mass'][0, 1] = 7
    result = run(**args)
    projected = args['position'].copy()
    projected[0, :, 0] = expected
    _exact(result.position, projected)
    _exact(result.velocity, 2 * (projected - args['position']))
    _exact(result.multiplier, np.array([[change]], dtype))


@pytest.mark.parametrize('rounds', [1, 5])
def test_fixed_ends_compliant_fold(dtype, rounds):
    args = _inputs(dtype, [[-0., 0, 0], [2, 0, 0], [1, 0, 0]], [[0, 1, 2]], [False])
    args['inv_mass'][:] = [0, .5, 0]
    args['velocity'][0, ::2] = 9
    args['rest_length'][:] = 2
    args['compliance'][:] = .5
    args['iterations'] = rounds
    result = run(**args)
    expected = args['position'].copy()
    expected[0, 1, 0] = 1.75
    _exact(result.position, expected)
    _exact(result.multiplier, np.array([[-.25]], dtype))
    _exact(result.velocity, 2 * (expected - args['position']))


@pytest.mark.parametrize('coordinates,weights,expected,change', [
    ([0, 0, 2], [1, 1, 1], [0, .5, 1.5], -.5),
    ([1, 1, 1], [1, 2, 3], [1, 1, 1], 0),
    ([0, 1, 3], [0, 1, 0], [0, 1, 3], 0),
    ([0, 1, 3], [0, 0, 0], [0, 1, 3], 0),
])
def test_zero_segments_and_response(dtype, coordinates, weights, expected, change):
    args = _inputs(dtype, [[value, 0, 0] for value in coordinates], [[0, 1, 2]], [False])
    args['inv_mass'][:] = weights
    args['rest_length'][:] = 1
    if change == 0:
        args['compliance'][:] = .25
    with np.errstate(all='raise'):
        result = run(**args)
    projected = args['position'].copy()
    projected[0, :, 0] = expected
    _exact(result.position, projected)
    _exact(result.velocity, 2 * (projected - args['position']))
    _exact(result.multiplier, np.array([[change]], dtype))


def _scalar(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
            chains, closed, valid, constraint_valid, iterations):
    start, speed, accel, weights, target, softness = [array.astype(float) for array in
                                                     (position, velocity, acceleration, inv_mass,
                                                      rest_length, compliance)]
    predicted = np.zeros_like(start)
    for env, node, axis in np.ndindex(start.shape):
        if valid[env, node]:
            predicted[env, node, axis] = start[env, node, axis]
            if weights[env, node]:
                predicted[env, node, axis] += timestep * (speed[env, node, axis] + timestep * accel[env, node, axis])
    projected = predicted.copy()
    total = np.zeros_like(target)
    for env, points in enumerate(projected):
        for _ in range(iterations):
            for column, chain in enumerate(chains):
                if not constraint_valid[env, column] or not all(valid[env, node] for node in chain):
                    continue
                path = list(chain) + ([chain[0]] if closed[column] else [])
                gradient = {node: [0., 0., 0.] for node in path}
                for slot, node in enumerate(path):
                    for neighbor in path[max(0, slot - 1):slot] + path[slot + 1:slot + 2]:
                        distance = math.dist(points[node], points[neighbor])
                        if distance:
                            for axis in range(3):
                                gradient[node][axis] += (points[node, axis] - points[neighbor, axis]) / distance
                mass = sum(weights[env, node] * sum(value**2 for value in vector)
                           for node, vector in gradient.items())
                if not mass:
                    continue
                alpha = softness[env, column] / timestep**2
                residual = _length(points, path) - target[env, column] + alpha * total[env, column]
                change = -residual / (mass + alpha)
                total[env, column] += change
                for node, vector in gradient.items():
                    for axis in range(3):
                        points[node, axis] += weights[env, node] * vector[axis] * change
    recovered = np.zeros_like(start)
    dynamic = valid & (weights > 0)
    recovered[dynamic] = (projected[dynamic] - start[dynamic]) / timestep
    return predicted, projected, recovered, total


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_shared_curves(dtype, count, rounds):
    args = _inputs(dtype, [[0, 0, 0], [1, .25, 0], [1, 1, .5], [0, 1, 0], [-.5, .5, 1]],
                   [[0, 1, 2, 3], [4, 1, 3], [2, 4]], [False, True, False], count)
    rng = np.random.default_rng(24)
    for field in ('velocity', 'acceleration'):
        args[field][:] = rng.uniform(-.125, .125, args[field].shape)
    args['inv_mass'][:] = [0, .5, 1, 2, 1]
    args['rest_length'][:] = rng.uniform([2.5, 3.75, 1.25], [3.25, 5, 2], (count, 3))
    args['compliance'][:] = [.125, .25, 0]
    args['constraint_valid'][1::3, 1] = False
    args['rest_length'][1::3, 1] = np.nan
    args['valid'][2::5, 2] = False
    args['iterations'] = rounds
    before = {key: value.copy() for key, value in args.items() if isinstance(value, np.ndarray)}
    expected = _scalar(**args)
    result = run(**args)
    for actual, reference in zip(result, expected, strict=True):
        _check(actual, reference, dtype)
    for key, snapshot in before.items():
        _exact(args[key], snapshot)
    inactive = ~args['valid'] | (args['inv_mass'] == 0)
    _exact(result.position[inactive], expected[1][inactive].astype(dtype))
    _exact(result.velocity[inactive], np.zeros_like(result.velocity[inactive]))
    disabled = ~args['constraint_valid'].copy()
    disabled[2::5, ::2] = True
    _exact(result.multiplier[disabled], np.zeros_like(result.multiplier[disabled]))
    if not rounds:
        _exact(result.position, result.predicted_position)
        _exact(result.multiplier, np.zeros_like(result.multiplier))


def test_closed_square_zero_target(dtype):
    args = _inputs(dtype, [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], [[0, 1, 2, 3]], [True])
    args['iterations'] = 3
    result = run(**args)
    center = np.array([[[1, 1, 0]] * 4], dtype)
    _exact(result.position, center)
    _exact(result.velocity, 2 * (center - args['position']))
    _exact(result.multiplier, np.array([[-1]], dtype))


def test_empty(dtype):
    args = _inputs(dtype, [[1, 2, 3]], [], [])
    args['velocity'][:] = 2
    result = run(**args)
    _exact(result.position, args['position'] + 1)
    _exact(result.velocity, args['velocity'])
    _exact(result.multiplier, np.empty((1, 0), dtype))


@pytest.mark.parametrize('field,value', [('timestep', 0), ('iterations', -1), ('iterations', True),
                                         ('chains', [[0, -1]]), ('chains', [[0, 2]]), ('chains', [[0]]),
                                         ('rest_length', np.array([[-1.]])), ('compliance', np.array([[np.inf]]))])
def test_invalid(field, value):
    args = _inputs(np.float64, [[0, 0, 0], [1, 0, 0]], [[0, 1]], [False])
    args[field] = value
    with pytest.raises(ValueError):
        run(**args)


CASES = [
    ('predict', 7, [[0, 1]], [False], 0),
    ('open', 1, [[0, 1, 2, 3]], [False], 1),
    ('loop', 7, [[3, 1, 2, 0]], [True], 2),
    ('revisit', 7, [[1, 3, 2, 1, 0]], [False], 2),
    ('coincident', 7, [[0, 1, 2, 3]], [False], 3),
    ('rigid', 7, [[1, 2, 4]], [True], 1),
    ('shared', 129, [[0, 1, 2], [3, 2, 4, 1]], [False, True], 3),
    ('disabled', 9, [[1, 2, 3], [0, 4]], [True, False], 1),
    ('straight', 1, [[0, 1, 2]], [False], 2),
]


def _frame(case, nenv, count):
    rng = np.random.default_rng(124 + nenv)
    points = np.array([[0, 0, 0], [1, .5, 0], [1, 1, 1], [2, 1, .5], [0, 2, 0]], np.float32)
    position = points + rng.uniform(-.15, .15, (nenv, 5, 3)).astype(np.float32)
    velocity = rng.uniform(-.3, .3, position.shape).astype(np.float32)
    acceleration = rng.uniform(-.4, .4, position.shape).astype(np.float32)
    mass = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    mass[:, 0] = 0
    valid = np.ones_like(mass, bool)
    rest = rng.uniform(2, 4, (nenv, count)).astype(np.float32)
    compliance = rng.uniform(.01, .08, rest.shape).astype(np.float32)
    enabled = np.ones_like(rest, bool)
    if case == 'rigid':
        compliance.fill(0)
    if case == 'straight':
        position.fill(0)
        position[:, 1:3, 0] = [1, 2]
        velocity.fill(0)
        acceleration.fill(0)
        mass[:, 2] = 0
        rest.fill(1)
    if case == 'coincident':
        for field in (position, velocity, acceleration):
            field[:, 2] = field[:, 1]
            field[0] = 0
    if nenv > 1:
        mass[1] = 0
        valid[2, 1] = False
        position[2, 1] = velocity[2, 1] = acceleration[2, 1] = mass[2, 1] = np.nan
        enabled[3, 0] = False
        rest[3, 0] = compliance[3, 0] = np.nan
    if case == 'disabled':
        enabled[:, 1] = False
        valid[4:, 3] = False
    step = .1 if case == 'straight' else .25
    return SimpleNamespace(nenv=nenv, timestep=np.full((nenv, 3), step, np.float32), original_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=mass,
                           rest_length=rest, compliance=compliance, valid=valid, constraint_valid=enabled)


def _execute(kernel, data, level, folder):
    from neuron_sim.runtime.conv import CAPACITY
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            art = folder / str(index)
            art.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(art),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            counts = tools['instruction_counts'](art)
            assert sum(counts.values()) > 0
        assert len(outputs) == 5
        for column, tile in enumerate(outputs):
            tail = data.original_position.shape[1:] if column < 3 else (data.rest_length.shape[1], 1)
            assert tile.shape == (128, 1, *tail)
            assert tile.dtype == (np.int32 if column == 4 else np.float32)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,chains,closed,iterations', CASES, ids=[case[0] for case in CASES])
def test_curve_length(case, nenv, chains, closed, iterations, level, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_curve_length.kernel import build
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _frame(case, nenv, len(chains))
    kernel = build(chains, closed, data.valid.shape[1], iterations)
    predicted, position, velocity, multiplier, active = _execute(kernel, data, level, tmp_path)
    step = data.timestep[0, 0]
    expected = run(step, data.original_position, data.initial_velocity, data.acceleration, data.inv_mass,
                   data.rest_length, data.compliance, chains, closed, data.valid, data.constraint_valid, iterations)
    enabled = data.constraint_valid.copy()
    affected = np.zeros_like(data.valid)
    for column, chain in enumerate(chains):
        enabled[:, column] &= data.valid[:, chain].all(axis=1)
        affected[:, chain] |= enabled[:, column, None]
    np.testing.assert_array_equal(active[..., 0], enabled.astype(np.int32), strict=True)
    fixed = ~data.valid | (data.inv_mass == 0)
    inactive = ~enabled | (expected.multiplier == 0)
    still = fixed | ~affected | inactive.all(axis=1, keepdims=True)
    for name, actual, reference, exact in zip(expected._fields, (predicted, position, velocity, multiplier[..., 0]),
                                             expected, (fixed, still, still, inactive), strict=True):
        np.testing.assert_array_equal(actual[exact].view(np.uint32), reference[exact].view(np.uint32), err_msg=name)
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        error = np.abs(actual.astype(np.float64) - reference)
        scale = 1 + np.abs(reference.astype(np.float64))
        if name == 'velocity':
            original = np.where(fixed[..., None], 0, data.original_position).astype(np.float64)
            scale = 1 + (np.abs(expected.position.astype(np.float64)) + np.abs(original)) / step
        ratio = (error / (16 * np.finfo(np.float32).eps * scale)).max()
        assert ratio <= 1, (name, ratio)
