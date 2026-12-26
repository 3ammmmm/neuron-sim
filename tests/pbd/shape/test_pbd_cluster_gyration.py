"""Independent point-pair checks for compliant cluster gyration, then compare all physical outputs of both NKI
execution paths to the reference.
"""

from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_cluster_gyration.reference import pbd_cluster_gyration
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype, terms=None, rounds=1):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * rounds * (1 + scale))
    assert np.all(ratio <= 1)


def _case(dtype, count=1):
    position = np.tile(np.array([[[0, 0, 0], [4, 0, 0]]], dtype), (count, 1, 1))
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                mass=np.tile(np.array([[1, 3]], dtype), (count, 1)), membership=np.ones((1, 2), bool),
                fixed=np.zeros((count, 2), bool), valid=np.ones((count, 2), bool), lower=np.zeros((count, 1), dtype),
                upper=np.ones((count, 1), dtype), compliance=np.full((count, 1), 0.25, dtype), iterations=1)


def _pair_moment(points, masses):
    total = sum(masses)
    return sum(masses[first] * masses[second] * np.dot(points[first] - points[second], points[first] - points[second])
               for first, second in combinations(range(len(points)), 2)) / total**2


def test_mass_center_and_difference_gradient(dtype):
    data = _case(dtype)
    data.update(position=np.array([[[1, -2, 3], [4, 1, -1], [-2, 3, 1]]], dtype),
                mass=np.array([[1, 2, 5]], dtype), membership=np.ones((1, 3), bool),
                valid=np.ones((1, 3), bool), fixed=np.array([[False, True, False]]), iterations=0)
    data['velocity'] = data['acceleration'] = np.zeros_like(data['position'])
    result = pbd_cluster_gyration(**data)
    points = data['position'][0].astype(float)
    masses = data['mass'][0].astype(float)
    _check(result.center, [[[-0.125, 1.875, 0.75]]], dtype)
    _check(result.radius_squared, [[_pair_moment(points, masses)]], dtype)
    difference = np.zeros_like(points)
    for index in np.ndindex(points.shape):
        shift = np.zeros_like(points)
        shift[index] = 1 / 64
        difference[index] = (_pair_moment(points + shift, masses) - _pair_moment(points - shift, masses)) * 32
    _check(result.gradient[0, 0], difference, dtype)
    np.testing.assert_array_equal(result.gradient.sum(axis=2), 0)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('lower,upper,expected', [(0, 1, -0.5), (5, 6, 0.5), (2, 4, 0), (3, 3, 0), (0, 3, 0)])
def test_analytic_pair(dtype, lower, upper, expected):
    data = _case(dtype)
    data['lower'].fill(lower)
    data['upper'].fill(upper)
    result = pbd_cluster_gyration(**data)
    delta = np.array([[[-1.5, 0, 0], [0.5, 0, 0]]]) * expected
    np.testing.assert_array_equal(result.multiplier, [[expected]])
    np.testing.assert_array_equal(result.position, data['position'] + delta)
    np.testing.assert_array_equal(result.velocity, delta * 2)
    np.testing.assert_array_equal(result.center, [[[3, 0, 0]]])
    np.testing.assert_array_equal(result.radius_squared, [[3 * (4 + 2 * expected)**2 / 16]])
    np.testing.assert_array_equal(result.reaction_impulse, 0)


def test_hard_cluster_scales_about_mass_center(dtype):
    points = np.random.default_rng(36).integers(-16, 17, (7, 4, 3)).astype(dtype) / 8
    masses = np.tile(np.array([1, 2, 2, 3], dtype), (7, 1))
    centers = np.average(points.astype(float), axis=1, weights=masses[0].astype(float))
    squared = np.array([_pair_moment(row.astype(float), mass.astype(float))
                        for row, mass in zip(points, masses, strict=True)])[:, None]
    zeros = np.zeros_like(points)
    fixed = np.zeros((7, 4), bool)
    result = pbd_cluster_gyration(0.5, points, zeros, zeros, masses, np.ones((1, 4), bool), fixed, ~fixed,
                                  np.zeros((7, 1), dtype), (squared / 2).astype(dtype), np.zeros((7, 1), dtype), 1)
    offset = points.astype(float) - centers[:, None]
    _check(result.position, centers[:, None] + 0.75 * offset, dtype)
    _check(result.velocity, -0.5 * offset, dtype)
    _check(result.multiplier, -np.ones((7, 1)), dtype)
    _check(result.radius_squared, squared * (9 / 16), dtype)
    _check(result.gradient[:, 0], 0.75 * offset * masses[..., None] / 4, dtype)
    np.testing.assert_array_equal(result.reaction_impulse, 0)


def test_release_after_tighter_cluster(dtype):
    data = _case(dtype)
    data['mass'].fill(1)
    data.update(membership=np.ones((2, 2), bool), lower=np.zeros((1, 2), dtype),
                upper=np.array([[3, 49 / 32]], dtype), compliance=np.zeros((1, 2), dtype))
    first = pbd_cluster_gyration(**data)
    np.testing.assert_array_equal(first.multiplier, [[-1 / 8, -1 / 4]])
    data['iterations'] = 2
    second = pbd_cluster_gyration(**data)
    np.testing.assert_array_equal(second.multiplier[:, 0], 0)
    assert second.multiplier[0, 1] < 0


def test_support_and_prediction(dtype):
    data = _case(dtype)
    data['position'][0, 1, 0] = 3
    data['fixed'][0, 0] = True
    data['velocity'][0, :, 0] = [8, 1]
    data['acceleration'][0, :, 0] = [9, 2]
    data['compliance'].fill(1 / 16)
    result = pbd_cluster_gyration(**data)
    np.testing.assert_array_equal(result.predicted_position, [[[0, 0, 0], [4, 0, 0]]])
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, [[-2]])
    np.testing.assert_array_equal(result.reaction_impulse, [[[6, 0, 0], [0, 0, 0]]])


def test_degenerate_and_fixed(dtype):
    data = _case(dtype, 4)
    data['position'][0] = dtype(0.3)
    data['fixed'][1] = True
    data['valid'][2, 0] = False
    data['valid'][3] = False
    for name in ('position', 'velocity', 'acceleration', 'mass'):
        data[name][~data['valid']] = np.nan
    data['lower'].fill(1)
    data['compliance'][:2] = 0
    data['iterations'] = 3
    with np.errstate(all='raise'):
        result = pbd_cluster_gyration(**data)
    np.testing.assert_array_equal(result.position, np.nan_to_num(data['position']))
    np.testing.assert_array_equal(result.center[:, 0], np.array([[0.3] * 3, [3, 0, 0], [4, 0, 0], [0, 0, 0]], dtype))
    np.testing.assert_array_equal(result.radius_squared[:, 0], [0, 3, 0, 0])
    np.testing.assert_array_equal(result.gradient[[0, 2, 3]], 0)
    for field in (result.multiplier, result.velocity, result.reaction_impulse):
        np.testing.assert_array_equal(field, 0)


def test_empty_clusters(dtype):
    data = _case(dtype)
    data['membership'] = np.empty((0, 2), bool)
    for name in ('lower', 'upper', 'compliance'):
        data[name] = np.empty((1, 0), dtype)
    data['velocity'].fill(2)
    result = pbd_cluster_gyration(**data)
    assert result.gradient.shape == (1, 0, 2, 3)
    np.testing.assert_array_equal(result.position, data['position'] + 1)
    np.testing.assert_array_equal(result.velocity, data['velocity'])


def test_rotated_translated_batch(dtype):
    data = _case(dtype, 129)
    directions = np.eye(3, dtype=dtype)[np.arange(129) % 3]
    directions[::2] *= -1
    origins = np.arange(387, dtype=dtype).reshape(129, 3) - 200
    data['position'][:, 0] = origins
    data['position'][:, 1] = origins + 4 * directions
    data['upper'][::3] = 3
    result = pbd_cluster_gyration(**data)
    expected = np.full((129, 1), -0.5, dtype)
    expected[::3] = 0
    delta = (expected * directions)[:, None] * np.array([[[-1.5], [0.5]]])
    np.testing.assert_array_equal(result.position, data['position'] + delta)
    np.testing.assert_array_equal(result.center[:, 0], origins + 3 * directions)
    np.testing.assert_array_equal(result.velocity, 2 * delta)
    np.testing.assert_array_equal(result.multiplier, expected)
    np.testing.assert_array_equal(result.gradient[:, 0, 1], (1.5 + 0.75 * expected) * directions)
    np.testing.assert_array_equal(result.gradient[:, 0, 0], -result.gradient[:, 0, 1])


@pytest.mark.parametrize('rounds', [1, 4])
def test_shared_node(dtype, rounds):
    data = _case(dtype)
    data.update(position=np.array([[[0, 0, 0], [4, 0, 0], [4, 2, 0]]], dtype),
                mass=np.array([[1, 3, 2]], dtype), membership=np.array([[1, 1, 0], [0, 1, 1]], bool),
                fixed=np.array([[True, False, False]]), valid=np.ones((1, 3), bool),
                lower=np.array([[0, 2]], dtype), upper=np.array([[1, 4]], dtype),
                compliance=np.array([[0.125, 0.25]], dtype), iterations=rounds)
    data['velocity'] = data['acceleration'] = np.zeros_like(data['position'])
    original = data['position'][0].astype(float)
    points = original.copy()
    impulses = np.zeros_like(points)
    multipliers = np.zeros(2)
    for _ in range(rounds):
        for edge, (factor, target, alpha, left, right) in enumerate([(3/16, 1, 0.5, 0, 1/3), (6/25, 2, 1, 1/3, 1/2)]):
            gap = points[edge + 1] - points[edge]
            slope = 2 * factor * gap
            residual = factor * (gap @ gap) - target + alpha * multipliers[edge]
            increment = -residual / ((left + right) * (slope @ slope) + alpha)
            multipliers[edge] += increment
            points[edge] -= left * increment * slope
            points[edge + 1] += right * increment * slope
            if edge == 0:
                impulses[0] -= 2 * increment * slope
    result = pbd_cluster_gyration(**data)
    _check(result.position[0], points, dtype)
    _check(result.velocity[0], 2 * (points - original), dtype, 2 * (abs(points) + abs(original)), rounds)
    _check(result.multiplier[0], multipliers, dtype)
    _check(result.reaction_impulse[0], impulses, dtype)
    np.testing.assert_array_equal(result.position[0, 0], original[0])
    np.testing.assert_array_equal(data['position'][0], original)
    for cluster, members in enumerate(data['membership']):
        masses = data['mass'][0, members].astype(float)
        _check(result.radius_squared[0, cluster], _pair_moment(points[members], masses), dtype)
        _check(result.center[0, cluster], np.average(points[members], axis=0, weights=masses), dtype)
        np.testing.assert_array_equal(result.gradient[0, cluster, ~members], 0)


@pytest.mark.parametrize('name,value', [('iterations', -1), ('iterations', True), ('timestep', 0), ('mass', 0),
                                        ('compliance', -1), ('upper', np.inf), ('lower', 2)])
def test_invalid_parameters(dtype, name, value):
    data = _case(dtype)
    if np.isscalar(data[name]):
        data[name] = value
    else:
        data[name].fill(value)
    with pytest.raises(ValueError):
        pbd_cluster_gyration(**data)


def _inputs(case, count):
    membership = np.array([[1, 1, 1, 0]], bool)
    if case == 'shared':
        membership = np.array([[1, 1, 0, 0], [0, 1, 1, 1]], bool)
    if case == 'invalid':
        membership = np.array([[1, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]], bool)
    if case == 'release':
        membership = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], bool)
    model = SimpleNamespace(membership=membership, timestep=0.5, iterations=0 if case == 'predict' else 2)
    position = np.tile(np.array([[1, -2, 0], [3, 0, 1], [-1, 1, 0], [2, 1, -1]], np.float32), (count, 1, 1))
    mass = np.tile(np.array([1, 2, 5, 2], np.float32), (count, 1))
    mass[:, 1] += np.arange(count) % 4
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    fixed = np.zeros_like(mass, bool)
    valid = np.ones_like(fixed)
    lower = np.zeros((count, len(membership)), np.float32)
    upper = np.ones_like(lower)
    compliance = np.full_like(lower, 0.125)
    if case == 'collapsed':
        position[::2] = 0.3
        fixed[1::2] = True
        lower.fill(1)
        compliance.fill(0)
    elif case == 'invalid':
        valid[:, 3] = False
        valid[1::3, 1] = False
        valid[2::3] = False
        mass[~valid] = 4096
        position[~valid] = [120, -80, 700]
        for field in (mass, position, acceleration, velocity):
            field[2::3] = np.nan
    elif case == 'shared':
        fixed[:, 0] = True
        lower[:, 1] = upper[:, 1] = 6
        position[-1, 1, 2] += 1
    elif case == 'support':
        fixed[:, 2] = True
        position[:, 2, 2] = -0.
        lower.fill(7)
        upper.fill(8)
        velocity[:, 0] = [0.5, 1, -0.5]
    elif case == 'predict':
        velocity[:] = [-1, 0.5, 1]
        acceleration[:, 1] = [1, 2, -3]
        fixed[:, 0] = True
    elif case == 'hard':
        compliance.fill(0)
    elif case == 'release':
        mass.fill(1)
        position[:, :2] = [[0, 0, 0], [4, 0, 0]]
        upper[:] = [3, 49 / 32]
        compliance.fill(0)
    return model, SimpleNamespace(nenv=count, position=position, velocity=velocity, acceleration=acceleration,
                                  mass=mass, fixed=fixed, valid=valid, lower=lower, upper=upper, compliance=compliance)


def _compiled(kernel, inputs, folder):
    compiler = compiled.fresh()
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    return outputs


@pytest.mark.parametrize('tier', [pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('hard', 1), ('support', 7), ('collapsed', 7), ('invalid', 7),
                                        ('predict', 7), ('shared', 129), ('release', 1)])
def test_gyration(tier, case, count, tmp_path):
    from neuron_sim.pbd.shape.pbd_cluster_gyration.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    model, data = _inputs(case, count)
    kernel = build(model)
    expected = pbd_cluster_gyration(**vars(model), **{name: getattr(data, name) for name in kernel.reads})
    assert kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        outputs = kernel.simulate_batch(*inputs) if tier == 'nki' else _compiled(kernel, inputs, tmp_path / str(index))
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        actual = np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all()
        if name in ('position', 'predicted_position', 'velocity', 'reaction_impulse'):
            exact = data.fixed | ~data.valid
            if name == 'reaction_impulse':
                exact = ~data.fixed | ~data.valid
            np.testing.assert_array_equal(actual[exact].view(np.uint32), target[exact].view(np.uint32), strict=True)
        if case == 'collapsed' or name == 'predicted_position':
            np.testing.assert_array_equal(actual, target, strict=True)
        if name == 'gradient':
            excluded = ~(model.membership & data.valid[:, None])
            np.testing.assert_array_equal(actual[excluded], 0)
        if case == 'release' and name == 'multiplier':
            assert actual[0, 0] == 0 and actual[0, 1] < 0
        if case == 'invalid' and name in ('center', 'radius_squared', 'gradient', 'multiplier'):
            np.testing.assert_array_equal(actual[:, 1:], 0)
        reference = target.astype(np.float64)
        error = np.abs(actual - reference)
        ratio = error / ((1 + np.abs(reference)) * (16 * np.finfo(np.float32).eps))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
    if case == 'shared':
        assert np.any(expected.multiplier[:, 0] < 0) and np.any(expected.multiplier[:, 1] > 0)
    if case == 'support':
        assert np.any(expected.reaction_impulse != 0)
