"""Expanded Cartesian constraints and closed-form region gap checks, then both physical execution paths
checked against the float32 region-gap recurrence.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_region_gap.reference import pbd_region_gap
from neuron_sim.pbd.shape.pbd_region_gap.reference import pbd_region_gap as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1, rows=1):
    shape = (count, rows)
    position = np.zeros((count, 4, 3), dtype)
    weights = np.zeros((*shape, 2, 4), dtype)
    weights[:, :, 0, 0] = weights[:, :, 1, 1] = 1
    direction = np.zeros((*shape, 3), dtype)
    direction[..., 0] = 1
    return dict(timestep=dtype(0.5), position=position, velocity=position.copy(), acceleration=position.copy(),
                inv_mass=np.ones((count, 4), dtype), valid=np.ones((count, 4), bool), weights=weights,
                direction=direction, lower=np.full(shape, -1, dtype), upper=np.ones(shape, dtype),
                compliance=np.zeros(shape, dtype), iterations=1)


def _dense(timestep, position, velocity, acceleration, inv_mass, valid, weights, direction,
           lower, upper, compliance, iterations):
    dt = float(timestep)
    moving = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], position, 0).astype(float)
    predicted[moving] += dt * velocity[moving].astype(float) + dt**2 * acceleration[moving].astype(float)
    final = predicted.copy()
    gradient = np.zeros((*lower.shape, position.shape[1], 3))
    gap = np.zeros(lower.shape)
    multiplier = np.zeros_like(gap)
    inactive = np.ones(lower.shape, bool)
    reaction = np.zeros_like(final)
    magnitude = np.zeros_like(final)
    for env, points in enumerate(predicted):
        matrix = gradient[env].reshape(lower.shape[1], points.size)
        for row, pair in enumerate(weights[env]):
            groups = np.where(valid[env], pair, 0).astype(float)
            if not groups.any(axis=1).all():
                continue
            maps = [np.kron(group / sum(group), np.eye(3)) for group in groups]
            matrix[row] = direction[env, row].astype(float) @ (maps[1] - maps[0])
        metric = np.diag(np.repeat(np.where(valid[env], inv_mass[env], 0).astype(float), 3))
        system = matrix @ metric @ matrix.T
        diagonal = system.diagonal().copy()
        inactive[env] = diagonal == 0
        np.fill_diagonal(system, 0)
        initial = matrix @ points.ravel()
        for _ in range(iterations):
            other = initial + system @ multiplier[env]
            for row in np.flatnonzero(~inactive[env]):
                divisor = diagonal[row] + float(compliance[env, row]) / dt**2
                push = max(0, lower[env, row] - other[row])
                pull = max(0, other[row] - upper[env, row])
                multiplier[env, row] = (push - pull) / divisor
        final[env] += (metric @ matrix.T @ multiplier[env]).reshape(points.shape)
        gap[env] = matrix @ final[env].ravel()
        fixed = valid[env] & ~moving[env]
        terms = -matrix.T * multiplier[env] / dt**2
        reaction[env, fixed] = terms.sum(axis=1).reshape(points.shape)[fixed]
        magnitude[env, fixed] = abs(terms).sum(axis=1).reshape(points.shape)[fixed]
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - position[moving]) / dt
    return (predicted, final, recovered, gap, gradient, multiplier, reaction, inactive), magnitude


def _reference_check(data):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected, magnitude = _dense(**data)
        result = pbd_region_gap(**data)
    for key, original in snapshots.items():
        np.testing.assert_array_equal(data[key], original, strict=True)
    dtype = data['position'].dtype
    for name, actual, ref in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.shape == ref.shape and actual.dtype == dtype
        scale = 1 + abs(ref)
        if name == 'support_reaction':
            scale = max(1, data['iterations']) * (1 + magnitude)
        ratio = (abs(actual - ref) / (16 * np.finfo(dtype).eps * scale)).max(initial=0)
        assert ratio <= 1, (name, ratio)
    np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
    valid = data['valid']
    fixed = valid & (data['inv_mass'] == 0)
    for points in (result.predicted_position, result.position):
        assert points[fixed].tobytes() == data['position'][fixed].tobytes()
        np.testing.assert_array_equal(points[~valid], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~valid], 0)
    np.testing.assert_array_equal(result.support_reaction[~fixed], 0)
    np.testing.assert_array_equal(result.multiplier[result.no_response], 0)
    if result.no_response.all() or not data['iterations']:
        assert result.position.tobytes() == result.predicted_position.tobytes()
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_expanded_matrix(dtype, count, iterations):
    data = _case(dtype, count, 3)
    rng = np.random.default_rng(72)
    for key in ('position', 'velocity', 'acceleration', 'direction'):
        data[key][:] = rng.uniform(-1, 1, data[key].shape)
    data['direction'] /= np.linalg.norm(data['direction'], axis=-1, keepdims=True)
    data['weights'][:] = rng.integers(1, 10, data['weights'].shape)
    data['inv_mass'][:] = [0, 0.5, 2, 1]
    data['valid'][::3, 3] = False
    data['weights'][::3, :, :, 3] = np.nan
    data['position'][::3, 3] = np.nan
    data['inv_mass'][::3, 3] = np.nan
    data['lower'][:] = [0.75, -2, -0.125]
    data['upper'][:] = [2, -0.75, 0.125]
    data['compliance'][:] = [0.25, 0.5, 0.125]
    data['iterations'] = iterations
    _reference_check(data)


@pytest.mark.parametrize('offset', [-8, 0, 8])
def test_reference_shared_node(dtype, offset):
    data = _case(dtype)
    data['weights'][0, 0] = [[3, 1, 0, 0], [0, 2, 6, 0]]
    data['position'][0, 2, 0] = offset
    data['inv_mass'][0] = [1, 16, 3, 0]
    data['compliance'][:] = 0.0625
    result = _reference_check(data)
    np.testing.assert_array_equal(result.gradient[0, 0, :, 0], [-0.75, 0, 0.75, 0])
    assert result.multiplier.item() == -2 * np.sign(offset)
    assert result.gap.item() == 1.5 * np.sign(offset)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('iterations', [1, 2, 4])
def test_reference_release(dtype, side, iterations):
    data = _case(dtype, rows=2)
    data['inv_mass'][0, 0] = 0
    data['lower'][:] = [1, 3] if side > 0 else -6
    data['upper'][:] = 6 if side > 0 else [-1, -3]
    data['iterations'] = iterations
    result = _reference_check(data)
    expected = {1: [1, 3], 2: [0, 2], 4: [0, 3]}[iterations]
    np.testing.assert_array_equal(result.multiplier[0], np.array(expected) * side)
    assert result.support_reaction[0, 0, 0] == 4 * side * sum(expected)


def test_zero_response(dtype):
    data = _case(dtype, rows=5)
    data['weights'][0] = [[[1, 0, 3, 0], [2, 0, 6, 0]], [[1, 0, 0, 0], [0, 1, 0, 0]],
                          [[0, 0, 0, 0], [0, 0, 1, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]],
                          [[1, 0, 1, 0], [0, 1, 1, 0]]]
    data['inv_mass'][0, :2] = 0
    data['valid'][0, 3] = False
    data['position'][0, :, 0] = [-0., -6, 1, 2]
    data['lower'][:] = 1
    data['compliance'][:] = 0.5
    data['direction'][0, 2:4] = np.nan
    data['velocity'][0, 2] = 1
    result = _reference_check(data)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.gap[0], [0, -6, 0, 0, -3])
    np.testing.assert_array_equal(result.gradient[0, [0, 2, 3]], 0)


def test_changed_direction(dtype):
    data = _case(dtype)
    data['position'][0, 1] = [3, -5, 1]
    data['lower'][:] = data['upper'][:] = -1
    for axis, expected in [([1, 0, 0], -2), ([0, 1, 0], 2), ([0, 0, -1], 0)]:
        data['direction'][:] = axis
        result = _reference_check(data)
        assert result.multiplier.item() == expected
        assert result.gap.item() == -1


def test_reference_no_regions(dtype):
    data = _case(dtype, rows=0)
    data['acceleration'][:] = -2
    _reference_check(data)


@pytest.mark.parametrize(('field', 'value'), [('weights', -1), ('direction', 0), ('compliance', -1),
                                             ('lower', 2), ('upper', np.nan), ('inv_mass', np.inf)])
def test_invalid_inputs(dtype, field, value):
    data = _case(dtype)
    data[field].flat[0] = value
    with pytest.raises(ValueError):
        pbd_region_gap(**data)


def _kernel_check(data, actual, expected):
    for name, result, target in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        scale = 1 + abs(target.astype(float))
        if name == 'support_reaction':
            terms = expected.gradient.astype(float) * expected.multiplier[:, :, None, None]
            scale = max(1, data['iterations']) * (1 + abs(terms).sum(axis=1) / float(data['timestep'])**2)
        ratio = abs(result.astype(float) - target) / (16 * np.finfo(np.float32).eps * scale)
        assert ratio.max(initial=0) <= 1, name
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    fixed = data['valid'] & (data['inv_mass'] == 0)
    stationary = fixed | ~data['valid']
    for result, target in zip(actual[:3], expected[:3], strict=True):
        assert result[stationary].tobytes() == target[stationary].tobytes()
    assert actual.support_reaction[~fixed].tobytes() == expected.support_reaction[~fixed].tobytes()
    assert actual.multiplier[expected.no_response].tobytes() == expected.multiplier[expected.no_response].tobytes()
    if not data['iterations'] or expected.no_response.all():
        assert actual.predicted_position.tobytes() == actual.position.tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_region_gap import kernel as region

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None, group=1):
        expected = reference(**data)
        model, packed = region.prepare(**data)
        label = 'first' if kernel is None else 'rebound'
        if kernel is None:
            kernel = region.build(model, G=group)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(kernel.batches(packed)):
            if request.param == 'trn2':
                folder = tmp_path / f'{label}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                outputs = kernel.simulate_batch(*args)
            assert len(outputs) == 8 and all(array.shape[:2] == (128, kernel.G) for array in outputs)
            assert outputs[-1].dtype == np.int32
            assert np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
        width = 128 * kernel.G
        assert len(batches) == (packed.nenv + width - 1) // width
        actual = region.unpack(batches, packed.nenv, data['position'].shape[1], data['lower'].shape[1])
        _kernel_check(data, actual, expected)
        return actual, kernel

    return execute


@pytest.mark.parametrize('offset', [-8, 0, 8])
def test_kernel_shared_node(run, offset):
    data = _case(np.float32)
    data['weights'][0, 0] = [[3, 1, 0, 0], [0, 2, 6, 0]]
    data['position'][0, 2, 0] = offset
    data['inv_mass'][0] = [1, 16, 3, 0]
    data['compliance'][:] = .0625
    actual, _ = run(data)
    np.testing.assert_array_equal(actual.gradient[0, 0, :, 0], [-.75, 0, .75, 0])
    assert actual.multiplier.item() == -2 * np.sign(offset)
    assert actual.gap.item() == 1.5 * np.sign(offset)


@pytest.mark.parametrize('count,iterations', [(1, 0), (7, 5), (129, 2)])
def test_coupled_rows(run, count, iterations):
    data = _case(np.float32, count, 3)
    rng = np.random.default_rng(72)
    for name in ('position', 'velocity', 'acceleration', 'direction'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    data['direction'] /= np.linalg.norm(data['direction'], axis=-1, keepdims=True)
    data['weights'][:] = rng.integers(1, 10, data['weights'].shape)
    data['inv_mass'][:] = [0, .5, 2, 1]
    data['valid'][::3, 3] = False
    data['weights'][::3, :, :, 3] = np.nan
    data['position'][::3, 3] = np.nan
    data['inv_mass'][::3, 3] = np.nan
    data['lower'][:] = [.75, -2, -.125]
    data['upper'][:] = [2, -.75, .125]
    data['compliance'][:] = [.25, .5, .125]
    data['iterations'] = iterations
    run(data)


def test_two_lanes(run):
    data = _case(np.float32, 129)
    data['position'][:, 1, 0] = np.arange(-64, 65) / 8
    data['inv_mass'][::2, 0] = 0
    data['weights'][1::2, 0, 1, 2] = 3
    run(data, group=2)


def test_rebind(run):
    data = _case(np.float32, 7)
    data['position'][:, 1] = [3, -5, 1]
    data['lower'][:] = data['upper'][:] = -1
    first, kernel = run(data)
    data['direction'][:] = [0, 1, 0]
    data['weights'][:, 0, 0] = [0, 0, 1, 3]
    data['valid'][::2, 3] = False
    data['timestep'] = .75
    second, _ = run(data, kernel)
    assert (first.multiplier < 0).all() and (second.multiplier > 0).all()
    np.testing.assert_array_equal(second.gradient[:2, 0, 2, 1], [-1, -.25])


def test_cancellation_fixed_and_empty(run):
    data = _case(np.float32, rows=5)
    data['weights'][0] = [[[1, 0, 3, 0], [2, 0, 6, 0]], [[1, 0, 0, 0], [0, 1, 0, 0]],
                          [[0, 0, 0, 0], [0, 0, 1, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]],
                          [[1, 0, 1, 0], [0, 1, 1, 0]]]
    data['inv_mass'][0, :2] = 0
    data['valid'][0, 3] = False
    data['position'][0, :, 0] = [-0., -6, 1, 2]
    data['lower'][:] = 1
    data['compliance'][:] = .5
    for name in ('direction', 'compliance', 'lower', 'upper'):
        data[name][0, 2:4] = np.nan
    data['velocity'][0, 2] = 1
    result, _ = run(data)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.gap[0], [0, -6, 0, 0, -3])


def test_proportional_groups(run):
    data = _case(np.float32, 15)
    data['weights'][:, 0, 0] = [1, 2, 3, 1]
    data['weights'][:, 0, 1] = np.arange(1, 16)[:, None] * data['weights'][:, 0, 0]
    data['lower'][:] = 1
    result, _ = run(data)
    np.testing.assert_array_equal(result.gradient, 0)
    assert result.no_response.all()


def test_kernel_release(run):
    data = _case(np.float32, rows=2)
    data['inv_mass'][0, 0] = 0
    data['lower'][:] = [1, 3]
    data['upper'][:] = 6
    data['iterations'] = 4
    result, _ = run(data)
    np.testing.assert_array_equal(result.multiplier[0], [0, 3])
    assert result.support_reaction[0, 0, 0] == 12


def test_kernel_no_regions(run):
    data = _case(np.float32, rows=0)
    data['acceleration'][:] = -2
    run(data)
