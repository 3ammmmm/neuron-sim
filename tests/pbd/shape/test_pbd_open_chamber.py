"""Independent vertical flux integration and coordinate differences on explicit caps, then the kernel.

The kernel cases compare both NKI execution levels against the independent float32 chamber step.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_open_chamber.reference import pbd_open_chamber
from tests.support import compiled

BOX = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
WALL = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                 [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
BASE = np.array([[0, 2, 1], [0, 3, 2]])
LID = np.array([[4, 5, 6], [4, 6, 7]])
TOP = [4, 7, 6, 5]
BOTTOM = [0, 1, 2, 3]
TOP_FAN = [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]
BOTTOM_FAN = [[1, 0, 9], [2, 1, 9], [3, 2, 9], [0, 3, 9]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), np.max(error / bound)


def _reference_case(dtype, count=1, holes=1):
    position = np.tile(BOX, (count, 1, 1)).astype(dtype)
    faces = [WALL, BASE, LID][:3 - holes]
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], dtype), rest_volume=np.full(count, .75, dtype),
                compliance=np.zeros(count, dtype), triangles=np.vstack(faces), rings=[TOP, BOTTOM][:holes],
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones(count, bool), iterations=0)


def _integral(points, holes):
    faces = [WALL, TOP_FAN if holes else LID, BOTTOM_FAN if holes == 2 else BASE]
    vertices = [points]
    if holes:
        vertices.append(points[..., 4:8, :].mean(axis=-2, keepdims=True))
    if holes == 2:
        vertices.append(points[..., :4, :].mean(axis=-2, keepdims=True))
    mesh = np.concatenate(vertices, axis=-2)
    first, second, third = (mesh[..., column, :] for column in np.vstack(faces).T)
    edge = second - first
    diagonal = third - first
    area = edge[..., 0] * diagonal[..., 1] - edge[..., 1] * diagonal[..., 0]
    return (area * (first[..., 2] + second[..., 2] + third[..., 2])).sum(axis=-1) / 6


def _difference(points, holes):
    """Volume is affine in any one coordinate, including through the means."""
    offsets = np.eye(24).reshape(24, 8, 3)
    plus = _integral(points[:, None] + offsets, holes)
    minus = _integral(points[:, None] - offsets, holes)
    return ((plus - minus) / 2).reshape(points.shape)


@pytest.mark.parametrize('holes', [0, 1, 2])
@pytest.mark.parametrize('heights,volume', [([1, 1, 1, 1], 1), ([1, 1.5, 1.75, 1.25], 1.375),
                                            ([1, 1, 2, 1], 1.25)])
def test_flux_and_gradient(dtype, holes, heights, volume):
    data = _reference_case(dtype, 2, holes)
    points = data['position']
    points[:, 4:, 2] = heights
    points[1] += [13, -9, 4]
    data['rings'].insert(0, [])
    result = pbd_open_chamber(**data)
    assert result.gradient.dtype == result.volume.dtype == dtype
    reference = points.astype(np.float64)
    _check(result.volume, _integral(reference, holes))
    _check(result.gradient, _difference(reference, holes))
    assert result.volume[0] == dtype(4/3 if not holes and heights[2] == 2 else volume)
    np.testing.assert_array_equal(result.volume[0], result.volume[1])
    np.testing.assert_array_equal(result.gradient[0], result.gradient[1])
    _check(result.gradient.sum(axis=1), np.zeros((2, 3)))


def test_triangular_opening_and_reversed_shell(dtype):
    data = _reference_case(dtype, 2)
    data['position'][:, 3] = [0, 0, 3]
    data['position'][:, 2] = [0, 2, 0]
    data['triangles'] = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2]])
    data['rings'] = [[1, 3, 2]]
    data['valid'][:, 4:] = False
    data['position'][:, 4:] = np.nan
    data['position'][1, :4] += [2, 4, -1]
    derivative = np.zeros((2, 8, 3))
    derivative[:, 1:4] = np.diag([1., .5, 1/3])
    derivative[:, 0] = [-1, -.5, -1/3]
    for sign in (1, -1):
        result = pbd_open_chamber(**data)
        _check(result.volume, np.full(2, sign))
        _check(result.gradient, derivative * sign)
        data['triangles'] = data['triangles'][:, ::-1]
        data['rings'] = [[2, 3, 1]]


def _replay(data, holes):
    original, velocity, acceleration, weights, target, compliance = (
        data[key].astype(np.float64) for key in
        ('position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume', 'compliance'))
    dt = data['timestep']
    predicted = original + np.where(weights[..., None] > 0, dt * (velocity + dt * acceleration), 0)
    points = predicted.copy()
    total = np.zeros_like(target)
    for _ in range(data['iterations']):
        gradient = _difference(points, holes)
        weighted = weights[..., None] * gradient
        response = (weighted * gradient).sum(axis=(1, 2))
        change = ((target - _integral(points, holes)) * dt**2 - compliance * total) / (response * dt**2 + compliance)
        points += weighted * change[:, None, None]
        total += change
    return predicted, points, (points - original) / dt, total, _integral(points, holes), _difference(points, holes)


@pytest.mark.parametrize('count,holes,iterations', [(1, 1, 1), (7, 1, 5), (129, 2, 4)])
def test_projection(dtype, count, holes, iterations):
    data = _reference_case(dtype, count, holes)
    rng = np.random.default_rng(69)
    data['iterations'] = iterations
    for name in ('position', 'velocity', 'acceleration'):
        data[name] += rng.uniform(-.125, .125, data[name].shape)
    data['inv_mass'][:] = rng.uniform(.25, 2, (count, 8))
    data['inv_mass'][:, [1, 6]] = 0
    data['inv_mass'][1::3, 4:] = 0
    data['compliance'][1:] = rng.uniform(.01, .2, count - 1)
    data['rest_volume'][:] = rng.uniform(.65, 1.25, count)
    expected = _replay(data, holes)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = pbd_open_chamber(**data)
    assert result.active.dtype == np.bool_ and result.active.all()
    for actual, reference in zip(result[:-1], expected, strict=True):
        assert actual.dtype == dtype
        _check(actual, reference)
    fixed = data['inv_mass'] == 0
    assert result.position[fixed].tobytes() == data['position'][fixed].tobytes()
    assert not result.velocity[fixed].view(np.uint8).any()


@pytest.mark.parametrize('sign', [1, -1])
def test_single_free_corner_in_mixed_batch(dtype, sign):
    data = _reference_case(dtype, 3)
    data['triangles'] = data['triangles'][:, ::sign]
    data['rings'] = [TOP[::sign]]
    data['iterations'] = 1
    data['constraint_valid'][1] = False
    data['valid'][2, 7] = False
    data['inv_mass'][:] = 0
    data['inv_mass'][:, 6] = 2
    data['rest_volume'][:] = sign * 1.125
    data['compliance'][:] = 1/32
    result = pbd_open_chamber(**data)
    expected = data['position'].copy()
    expected[2, 7] = 0
    np.testing.assert_array_equal(result.active, [True, False, False])
    np.testing.assert_array_equal(result.predicted_position, expected)
    gradient = _difference(expected[:1].astype(np.float64), 1)[0, 6]
    change = .125 / (2 * (gradient @ gradient) + .125)
    speed = np.zeros_like(expected, dtype=np.float64)
    speed[0, 6] = 4 * change * gradient
    _check(result.multiplier, np.array([sign * change, 0, 0]))
    _check(result.velocity, speed)
    _check(result.position, expected + speed / 2)
    assert result.position[1:].tobytes() == expected[1:].tobytes()
    assert not result.velocity[1:].view(np.uint8).any()
    assert not result.multiplier[1:].view(np.uint8).any()


def test_inactive_fixed_and_collapsed(dtype):
    data = _reference_case(dtype, 5)
    data['iterations'] = 3
    data['constraint_valid'][0] = False
    data['valid'][1, 5] = False
    data['position'][1, 5] = np.nan
    data['rest_volume'][:2] = np.nan
    data['compliance'][:] = [np.nan, np.nan, .5, 0, .25]
    data['inv_mass'][2] = 0
    data['position'][3:] = 0
    data['velocity'][:] = .25
    data['acceleration'][:] = .5
    result = pbd_open_chamber(**data)
    expected = data['position'].copy()
    expected[data['inv_mass'] > 0] += .25
    expected[1, 5] = 0
    speed = np.full_like(expected, .5)
    speed[1, 5] = speed[2] = 0
    np.testing.assert_array_equal(result.active, [False, False, True, True, True])
    np.testing.assert_array_equal(result.volume, [0, 0, 1, 0, 0])
    _check(result.gradient[2:3], _difference(expected[2:3].astype(np.float64), 1))
    assert not result.gradient[[0, 1, 3, 4]].view(np.uint8).any()
    assert not result.multiplier.view(np.uint8).any()
    assert result.position.tobytes() == result.predicted_position.tobytes() == expected.tobytes()
    assert result.velocity.tobytes() == speed.tobytes()


@pytest.mark.parametrize('rings', [[], [[]], [[4]], [[4, 7]], [[4, 7, 6, 4]], [[4, 7, 6, 8]],
                                  [[4, 7, 6, -1]], [[4., 7., 6., 5.]], [TOP[::-1]], [TOP, TOP],
                                  [[4, 6, 7, 5]], [[4, 7, 6]], [TOP, BOTTOM]])
def test_invalid_boundary(rings):
    data = _reference_case(np.float64)
    data['rings'] = rings
    data['constraint_valid'][:] = False
    with pytest.raises(ValueError):
        pbd_open_chamber(**data)


CASES = ('fan', 'oblique', 'two_rings', 'fixed_rim', 'no_response', 'isolation', 'tail129',
         'switch', 'closed', 'triangle', 'reverse')
BOUND = 16 * np.finfo(np.float32).eps


def _kernel_case(name, frame=0):
    count = {'fan': 1, 'tail129': 129}.get(name, 7)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1.25], [1, 1, 1.75], [0, 1, 1.5], [2, 3, 4]], np.float32)
    walls = []
    for node in range(4):
        successor = (node + 1) % 4
        walls.extend([[node, successor, successor + 4], [node, successor + 4, node + 4]])
    rings = [[4, 7, 6, 5], [0, 1, 2, 3]]
    if name in ('fan', 'oblique', 'fixed_rim', 'closed'):
        walls.extend([[0, 2, 1], [0, 3, 2]])
        rings.pop()
    if name == 'closed':
        walls.extend([[4, 5, 6], [4, 6, 7]])
        rings.clear()
    if name == 'triangle':
        walls = [[0, 2, 1], [0, 1, 4], [0, 4, 2]]
        rings = [[1, 4, 2]]
    triangles = np.array(walls, np.int32)
    if name == 'reverse':
        triangles = triangles[:, ::-1]
        rings = [ring[::-1] for ring in rings]
    if frame:
        permutation = np.array([6, 1, 8, 0, 4, 3, 7, 5, 2], np.int32)
        triangles = permutation[triangles]
        rings = [permutation[ring] for ring in rings[::-1]]
    rng = np.random.default_rng(169 + count)
    position = np.tile(vertices, (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    if name not in ('fan', 'oblique'):
        position += rng.uniform(-.08, .08, position.shape).astype(np.float32)
        velocity[:] = rng.uniform(-.15, .15, velocity.shape)
        acceleration[:] = rng.uniform(-.3, .3, acceleration.shape)
    weights = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    weights[1::2, 0] = 0
    if name == 'fixed_rim':
        weights[:, 4:8] = 0
    if name == 'no_response':
        weights[:] = 0
        weights[0] = 1
        position[0] = velocity[0] = acceleration[0] = 0
    valid = np.ones(weights.shape, bool)
    enabled = np.ones(count, bool)
    target = rng.uniform(.8, 1.4, count).astype(np.float32)
    if name == 'reverse':
        target *= -1
    compliance = np.linspace(0., .1, count, dtype=np.float32)
    if name in ('isolation', 'tail129'):
        valid[1, 5] = valid[3, 8] = False
        position[~valid] = velocity[~valid] = weights[~valid] = np.nan
        enabled[2] = False
        target[1:3] = np.nan
        compliance[1:3] = np.inf
        acceleration[4, 0] = np.inf
        weights[4, 0] = 0
        position[5, 6, 1] = np.nan
        position[6, 8, 2] = np.nan
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=weights, rest_volume=target, compliance=compliance, triangles=triangles, rings=rings,
                valid=valid, constraint_valid=enabled, iterations=0 if name == 'fan' else 3)


def _pack(case):
    count = len(case['position'])
    data = SimpleNamespace(nenv=count, **case)
    data.timestep = np.full(count, data.timestep, np.float32)
    data.triangles = np.broadcast_to(data.triangles, (count, *data.triangles.shape))
    indices = np.concatenate(data.rings) if data.rings else np.zeros(1, np.int32)
    data.rings = np.broadcast_to(indices, (count, indices.size))
    return data


def _compare(case, batches):
    reference = pbd_open_chamber(**case)
    count = len(reference.active)
    fixed = ~case['valid'] | (case['inv_mass'] == 0)
    unused = ~np.isin(np.arange(fixed.shape[1]), case['triangles'])
    free = ~reference.active | np.all(case['inv_mass'] == 0, axis=1) | np.all(reference.gradient == 0, axis=(1, 2))
    for name, parts, expected in zip(reference._fields, zip(*batches, strict=True), reference, strict=True):
        actual = np.concatenate(parts)[:count].reshape(expected.shape)
        if name == 'active':
            np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
            continue
        assert actual.dtype == expected.dtype == np.float32
        if name in ('position', 'velocity', 'predicted_position'):
            exact = fixed | free[:, None] | unused
        elif name == 'gradient':
            exact = ~reference.active[:, None] | unused | ~case['valid']
        else:
            exact = free if name == 'multiplier' else ~reference.active
        np.testing.assert_array_equal(actual[exact].view(np.uint32), expected[exact].view(np.uint32), err_msg=name)
        np.testing.assert_array_equal(actual[~np.isfinite(expected)], expected[~np.isfinite(expected)])
        finite = np.isfinite(expected)
        target = expected[finite].astype(np.float64)
        ratio = np.max(abs(actual[finite] - target) / (BOUND * (1 + abs(target))), initial=0.)
        assert ratio <= 1, (name, ratio)
    if not case['iterations']:
        np.testing.assert_array_equal(reference.volume, [1.375])
        np.testing.assert_allclose(reference.gradient[0, 4:8, 2], .25, rtol=0, atol=BOUND)


def _run(name, compiler=None, folder=None):
    from neuron_sim.pbd.shape.pbd_open_chamber import kernel as chamber
    from neuron_sim.runtime.conv import CAPACITY

    first = _kernel_case(name)
    kernel = chamber.build(first['position'].shape[1], len(first['triangles']), tuple(map(len, first['rings'])),
                           first['iterations'])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    for frame in range(2 if name == 'switch' else 1):
        case = _kernel_case(name, frame) if frame else first
        data = _pack(case)
        batches = []
        for batch, args in enumerate(kernel.batches(data)):
            if compiler is None:
                outputs = kernel.simulate_batch(*args)
            else:
                art = folder / f'{frame}_{batch}'
                art.mkdir()
                neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(art),
                                                        simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                stats = compiler['instruction_counts'](art)
                assert stats['TENSOR_REDUCE'] > 0
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        _compare(case, batches)


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    _run(name)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    _run(name, compiled.namespace(), tmp_path)
