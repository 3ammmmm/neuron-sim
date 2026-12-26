"""Box-face enumeration and independent particle replay for shared slack, then all seven pool outputs checked
on NKI and simulated trn2 binaries.
"""

from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_slack_pool.reference import pbd_slack_pool
from neuron_sim.pbd.chains.pbd_slack_pool.reference import pbd_slack_pool as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, coordinates, paths, environments=1):
    position = np.zeros((environments, len(coordinates), 3), dtype=dtype)
    position[..., 0] = coordinates
    branches = np.ones((environments, len(paths)), dtype=dtype)
    pool = np.ones(environments, dtype=dtype)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], dtype=dtype), rest_length=branches.copy(), lower=branches * 0,
                upper=branches * 8, weight=branches.copy(), budget=pool.copy(), compliance=pool * 0, paths=paths,
                valid=np.ones(position.shape[:2], bool), branch_valid=branches.astype(bool), iterations=1)


def _enumerate(need, lower, upper, weights, budget):
    best = np.clip(need, lower, upper)
    if best.sum() <= budget:
        return best
    minimum = np.inf
    for face in product((-1, 0, 1), repeat=len(need)):
        state = np.array(face)
        free = state == 0
        candidate = np.where(state < 0, lower, upper)
        available = budget - candidate[~free].sum()
        if free.any():
            system = np.diag(np.append(weights[free], 0.))
            system[-1, :-1] = system[:-1, -1] = 1
            rhs = np.append((weights * need)[free], available)
            candidate[free] = np.linalg.solve(system, rhs)[:-1]
        elif available != 0:
            continue
        if np.any(candidate < lower) or np.any(candidate > upper):
            continue
        objective = weights @ (candidate - need)**2
        if objective < minimum:
            best, minimum = candidate, objective
    assert np.isfinite(minimum)
    return best


def _reference(data):
    dt = data['timestep']
    valid = data['valid']
    mass = np.where(valid, data['inv_mass'], 0).astype(float)
    dynamic = mass > 0
    predicted = np.where(valid[..., None], data['position'], 0).astype(float)
    velocity = data['velocity'][dynamic].astype(float)
    predicted[dynamic] += dt * (velocity + dt * data['acceleration'][dynamic].astype(float))
    final = predicted.copy()
    multiplier = np.zeros(len(final))
    allocation = np.zeros(data['lower'].shape)
    released = np.ones(allocation.shape, bool)
    for env, points in enumerate(final):
        indices = [index for index, path in enumerate(data['paths'])
                   if data['branch_valid'][env, index] and valid[env, path].all()]
        lower, upper, weights, rest = (data[key][env, indices].astype(float)
                                       for key in ('lower', 'upper', 'weight', 'rest_length'))
        alpha = float(data['compliance'][env]) / dt**2
        for turn in range(data['iterations'] + 1):
            gradients = np.zeros((len(indices), *points.shape))
            lengths = np.zeros(len(indices))
            for local, index in enumerate(indices):
                for first, last in pairwise(data['paths'][index]):
                    edge = points[last] - points[first]
                    size = np.linalg.norm(edge)
                    lengths[local] += size
                    if size:
                        gradients[local, first] -= edge / size
                        gradients[local, last] += edge / size
            need = np.maximum(lengths - rest, 0)
            share = _enumerate(need, lower, upper, weights, float(data['budget'][env]))
            tight = need > share
            if turn == data['iterations']:
                allocation[env, indices] = share
                released[env, indices] = ~tight
                break
            if not tight.any():
                multiplier[env] = 0
                continue
            gradient = gradients[tight].sum(axis=0)
            response = mass[env] @ np.sum(gradient**2, axis=1)
            if response:
                error = (need[tight] - share[tight]).sum()
                updated = (response * multiplier[env] - error) / (response + alpha)
                points[dynamic[env]] += ((updated - multiplier[env]) * mass[env, :, None] * gradient)[dynamic[env]]
                multiplier[env] = updated
    velocity = np.zeros_like(final)
    velocity[dynamic] = (final[dynamic] - data['position'][dynamic]) / dt
    remaining = np.maximum(data['budget'] - allocation.sum(axis=1), 0)
    return predicted, final, velocity, multiplier, allocation, remaining, released


def _reference_check(data):
    actual = pbd_slack_pool(**data)
    expected = _reference(data)
    dtype = data['position'].dtype
    maximum = 0.
    for value, ref in zip(actual[:-1], expected[:-1], strict=True):
        assert value.dtype == dtype and value.shape == ref.shape
        bound = 16 * np.finfo(dtype).eps * (np.abs(ref) + 1)
        ratio = np.abs(value.astype(float) - ref) / bound
        assert np.all(ratio <= 1), (ratio.max(), value, ref)
        maximum = max(maximum, ratio.max(initial=0))
    assert actual.released.dtype == np.bool_
    np.testing.assert_array_equal(actual.released, expected[-1])
    fixed = data['inv_mass'] == 0
    assert actual.position[fixed].tobytes() == expected[1][fixed].astype(dtype).tobytes()
    assert actual.velocity[fixed].tobytes() == np.zeros_like(actual.velocity[fixed]).tobytes()
    return actual


@pytest.mark.parametrize('budget, expected', [(12, [3, 2, 1]), (6, [3, 2, 1]), (2.5, [1, 1, .5]), (0, [0, 0, 0])])
def test_weighted_budget(dtype, budget, expected):
    data = _case(dtype, [0, 4, 3, 2], [[0, 1], [0, 2], [0, 3]])
    data['iterations'] = 0
    data['weight'][0] = [1, 2, 4]
    data['budget'][:] = budget
    result = _reference_check(data)
    np.testing.assert_array_equal(result.allocation[0], expected)
    assert result.remaining[0] == budget - sum(expected)
    assert result.position.tobytes() == data['position'].tobytes()


@pytest.mark.parametrize('budget', [1., 1.5, 2.75, 5., 12.])
def test_bounds_and_reservations(dtype, budget):
    data = _case(dtype, [0, 7, 4, .5, 2], [[0, 1], [0, 2], [0, 3], [0, 4]])
    data['iterations'] = 0
    data['lower'][0] = [0, .25, .5, .25]
    data['upper'][0] = [1, 4, 2, .25]
    data['weight'][0] = [1, 3, 2, 4]
    data['budget'][:] = budget
    result = _reference_check(data)
    assert result.allocation[0, 2] == .5 and result.allocation[0, 3] == .25
    assert result.allocation.sum() <= budget


def test_no_double_spending(dtype):
    data = _case(dtype, [0, 3, 0, 3], [[0, 1], [2, 3]])
    data['budget'][:] = 2
    data['inv_mass'][:, ::2] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 2, 0, 2])
    np.testing.assert_array_equal(result.allocation, [[1, 1]])
    assert result.multiplier[0] == -1 and result.remaining[0] == 0


def test_saturated_only(dtype):
    data = _case(dtype, [0, 4, .5, 2], [[0, 1], [0, 2], [0, 3]])
    data['upper'][0, 0] = 1
    data['budget'][:] = 8
    data['inv_mass'][0, 0] = 0
    data['compliance'][:] = .25
    result = _reference_check(data)
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 3, .5, 2])
    np.testing.assert_array_equal(result.released, [[False, True, True]])
    assert result.remaining[0] == 6


@pytest.mark.parametrize('rounds', [1, 5])
def test_shared_gradient(dtype, rounds):
    data = _case(dtype, [-0., 3, 4], [[0, 0, 1], [2, 0]])
    data['inv_mass'][0, 1:] = 0
    data['compliance'][:] = 1
    data['iterations'] = rounds
    result = _reference_check(data)
    assert result.position[0, 0, 0] == 1 and result.multiplier[0] == -.5


@pytest.mark.parametrize('fixed', [True, False])
def test_no_response(dtype, fixed):
    data = _case(dtype, [-3, -0., 3], [[0, 1], [1, 2]])
    data['inv_mass'][0] = [0, int(not fixed), 0]
    data['compliance'][:] = .25
    result = _reference_check(data)
    assert result.position.tobytes() == result.predicted_position.tobytes()
    assert result.multiplier.tobytes() == np.zeros(1, dtype).tobytes()


def test_release_between_rounds(dtype):
    data = _case(dtype, [0, 1.25, 4], [[0, 1], [0, 2]])
    data['inv_mass'][0, 0] = 0
    data['budget'][:] = 0
    data['compliance'][:] = .5
    data['iterations'] = 3
    result = _reference_check(data)
    np.testing.assert_array_equal(result.released, [[True, False]])
    assert result.position[0, 1, 0] == .4375


def test_local_revocation(dtype):
    data = _case(dtype, [0, 3, 3], [[0, 1], [0, 2]], 3)
    data['budget'][:] = 2
    data['inv_mass'][:, 0] = 0
    data['branch_valid'][1, 0] = False
    data['valid'][2, 2] = False
    data['lower'][1, 0] = data['weight'][2, 1] = np.nan
    result = _reference_check(data)
    np.testing.assert_array_equal(result.allocation, [[1, 1], [0, 2], [2, 0]])
    np.testing.assert_array_equal(result.position[:, :, 0], [[0, 2, 2], [0, 3, 3], [0, 3, 0]])


@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_batch_replay(dtype, rounds):
    data = _case(dtype, [0, 2, 3, 4, 5, 1], [[0, 1, 2], [1, 3], [4, 3, 4], [0, 5]], 129)
    rng = np.random.default_rng(972)
    data['position'][..., 1:] = rng.uniform(-.5, .5, (129, 6, 2))
    for key in ('velocity', 'acceleration'):
        data[key][:] = rng.uniform(-.125, .125, (129, 6, 3))
    data['inv_mass'][:] = [0, .5, 1, 2, 1, 1]
    data['branch_valid'][::3, 1] = False
    data['valid'][::5, 4] = False
    data['rest_length'][:] = [1, .5, .75, 2]
    data['lower'][:] = [.125, .125, 0, 0]
    data['upper'][:] = [1, 2, .75, 1]
    data['weight'][:] = [1, 2, 1, 3]
    data['budget'][:] = rng.uniform(.5, 2.5, 129)
    data['compliance'][:] = rng.uniform(1, 2, 129)
    data['iterations'] = rounds
    _reference_check(data)


def test_empty(dtype):
    data = _case(dtype, [1, 2], [])
    data['velocity'][0, 0, 0] = 2
    result = _reference_check(data)
    assert result.position[0, 0, 0] == 2 and result.remaining[0] == 1


@pytest.mark.parametrize('key, value', [('lower', 2), ('upper', -1), ('weight', 0), ('budget', np.inf),
                                        ('compliance', -1), ('rest_length', np.nan)])
def test_invalid_pool(key, value):
    data = _case(np.float64, [0, 2], [[0, 1]])
    data[key][:] = value
    with pytest.raises(ValueError):
        pbd_slack_pool(**data)


def _scene(case, size):
    rng = np.random.default_rng(197)
    paths = [[0, 1], [0, 2], [2, 3, 4]]
    position = rng.uniform(-1, 1, (size, 5, 3)).astype(np.float32)
    position[:, 4, 1] = -0.
    velocity, acceleration = rng.uniform(-.1, .1, (2, *position.shape)).astype(np.float32)
    mass = rng.uniform(.5, 1.5, (size, 5)).astype(np.float32)
    mass[:, 4] = 0
    valid = np.ones_like(mass, bool)
    iterations = 2
    if case == 'double':
        paths = [[0, 1], [2, 3]]
        position.fill(0)
        position[:, [1, 3], 0] = 3
        velocity.fill(0)
        acceleration.fill(0)
        mass[:] = [0, 1, 0, 1, 0]
        iterations = 1
    elif case == 'release':
        paths = [[0, 1], [0, 2]]
        position.fill(0)
        position[:, :, 0] = [0, 1.25, 4, 0, 0]
        velocity.fill(0)
        acceleration.fill(0)
        mass[:] = [0, 1, 1, 0, 0]
        iterations = 3
    elif case == 'empty':
        paths = []
    elif case == 'fixed':
        mass.fill(0)
    elif case == 'saturation':
        iterations = 0
        position.fill(0)
        position[:, :, 0] = [0, 5, 3, 3.5, 4]
        velocity.fill(0)
        acceleration.fill(0)
    elif case == 'repeated':
        paths = [[0, 1, 0, 2], [2, 0], [3, 3, 4]]
    shape = (size, len(paths))
    rest = np.full(shape, .25, np.float32)
    lower = np.zeros(shape, np.float32)
    upper = np.full(shape, 6, np.float32)
    weight = rng.uniform(.5, 2., shape).astype(np.float32)
    budget = rng.uniform(.1, .6, size).astype(np.float32)
    compliance = np.full(size, .75, np.float32)
    enabled = np.ones(shape, bool)
    if case == 'double':
        weight.fill(1)
        budget.fill(2)
        rest.fill(1)
        compliance.fill(0)
    elif case == 'release':
        rest.fill(1)
        budget.fill(0)
        compliance.fill(.5)
    elif case == 'ample':
        budget.fill(20)
    elif case == 'saturation':
        upper[:, 0] = .5
        lower[:, 2] = .5
        weight[:] = [1, 2, .5]
        budget[:] = [1, 1.75, 3, 4, 5, .5]
    elif case == 'disabled':
        enabled[:, :2] = False
        valid[:, 3] = False
        mass[~valid] = position[~valid] = np.nan
        lower.fill(np.nan)
        weight.fill(np.nan)
    elif case == 'replay':
        valid[::5, 3] = False
        position[~valid] = np.nan
        enabled[1::4, 0] = False
        upper[~enabled] = np.nan
        lower[:, 1] = .0625
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, rest_length=rest, lower=lower, upper=upper, weight=weight, budget=budget,
                compliance=compliance, paths=paths, valid=valid, branch_valid=enabled, iterations=iterations)


def _compiled(kernel, data, folder):
    from neuron_sim.pbd.chains.pbd_slack_pool import kernel as pool
    compile_trn2 = compiled.namespace()['compile_trn2']
    size, nodes = data['inv_mass'].shape
    inputs = SimpleNamespace(nenv=size, **data)
    inputs.timestep = np.broadcast_to(data['timestep'], (size, 3))
    branch = (len(data['paths']), 1)
    tails = dict(zip(pool.BINDING.writes, [(nodes, 3)] * 3 + [(1, 1), branch, (1, 1), branch], strict=True))
    batches = []
    for index, args in enumerate(kernel.batches(inputs)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            assert tile.dtype == np.float32 and tile.shape == (128, 1, *tails[name])
            if name == 'released':
                assert np.isin(tile, [0., 1.]).all()
        batches.append(outputs)
    result = dict(allocation=np.empty_like(data['lower']), released=np.empty_like(data['branch_valid']))
    for name, parts in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
        tile = np.concatenate(parts)[:size, 0]
        if name in ('allocation', 'released'):
            tile = tile[:, :, 0]
        elif name in ('multiplier', 'remaining'):
            tile = tile[:, 0, 0]
        result[name] = tile.astype(bool) if name == 'released' else tile
    return pool.SlackPoolStep(**result)


def _kernel_check(actual, expected, data):
    for name, result, truth in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == truth.shape and result.dtype == truth.dtype
        if name == 'released':
            np.testing.assert_array_equal(result, truth)
        elif truth.size:
            assert result.dtype == np.float32 and np.isfinite(result).all()
            truth = truth.astype(np.float64)
            error = np.abs(result - truth)
            fraction = error / (16 * np.finfo(np.float32).eps * (np.abs(truth) + 1))
            worst = np.unravel_index(fraction.argmax(), fraction.shape)
            assert fraction.max() <= 1, (name, worst, result[worst], truth[worst])
    fixed = data['valid'] & (data['inv_mass'] == 0)
    for points in (actual.predicted_position, actual.position):
        assert points[fixed].tobytes() == data['position'][fixed].tobytes()
        assert not points[~data['valid']].any()
    assert not actual.velocity[fixed | ~data['valid']].any()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,size', [('double', 1), ('ample', 7), ('saturation', 6), ('disabled', 3), ('release', 1),
                                       ('fixed', 4), ('repeated', 11), ('replay', 129), ('empty', 2)])
def test_pool(level, case, size, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_slack_pool import kernel as pool
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _scene(case, size)
    kernel = pool.build(data['paths'], data['position'].shape[1], data['iterations'])
    expected_inputs = data.copy()
    for frame in range(2 if case == 'replay' else 1):
        expected = reference(**expected_inputs)
        actual = pool.pbd_slack_pool(**data) if level == 'nki' else _compiled(kernel, data, tmp_path / str(frame))
        _kernel_check(actual, expected, data)
        if case == 'double':
            np.testing.assert_array_equal(actual.position[0, [1, 3], 0], [2, 2])
            np.testing.assert_array_equal(actual.allocation, [[1, 1]])
            assert expected.multiplier[0] == -1 and actual.remaining[0] == 0
        if case == 'release':
            np.testing.assert_array_equal(actual.released, [[True, False]])
            assert expected.position[0, 1, 0] == .4375
        if case in ('fixed', 'ample', 'disabled', 'empty', 'saturation'):
            assert actual.position.tobytes() == actual.predicted_position.tobytes()
            assert not actual.multiplier.any()
        if case == 'replay' and frame == 0:
            assert (actual.allocation[:, 1] > 0).all()
            enabled = data['branch_valid'].copy()
            enabled[:, 1] = False
            budget = data['budget'] + np.float32(.5)
            budget[::3] = 0
            for inputs, step in ((data, actual), (expected_inputs, expected)):
                inputs.update(position=step.position, velocity=step.velocity, branch_valid=enabled, budget=budget)
        elif case == 'replay':
            assert not actual.allocation[:, 1].any() and actual.released[:, 1].all()
