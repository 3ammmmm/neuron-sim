"""Exercise the same regional projections in NKI and trn2 instruction simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_inertia_shape.reference import pbd_inertia_shape
from tests.support import compiled

COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)


def case(dtype, count=1, regions=1):
    nodes = np.vstack((np.eye(3), -np.eye(3), [0.5, -0.25, 0.75]))
    position = np.tile(nodes.astype(dtype), (count, 1, 1))
    mass = np.ones(position.shape[:2], dtype=dtype)
    frame = np.tile(np.eye(3, dtype=dtype), (count, regions, 1, 1))
    membership = np.ones((regions, len(nodes)), bool)
    membership[:, -1] = False
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), mass=mass, membership=membership,
                fixed=np.zeros_like(mass, bool), valid=np.ones_like(mass, bool),
                frame=frame, target=frame / 3, iterations=1)


def run(data):
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_inertia_shape(**data)
    for name, saved in before.items():
        np.testing.assert_array_equal(data[name], saved)
    for field in result:
        assert field.dtype == data['position'].dtype
        assert np.isfinite(field).all()
    return result


@pytest.mark.parametrize('axis', [3, 4, 5])
def test_equal_trace_shear(dtype, axis):
    data = case(dtype)
    first, second = COMPONENTS[axis]
    data['target'][0, 0, first, second] = data['target'][0, 0, second, first] = 1 / 16
    result = run(data)
    expected = data['position'].copy()
    expected[0, [first, first + 3], second] = [3 / 32, -3 / 32]
    expected[0, [second, second + 3], first] = [3 / 32, -3 / 32]
    check(result.multiplier, np.eye(6)[axis] * 9 / 16)
    check(result.position, expected)
    check(result.velocity, 2 * (expected - data['position']))
    check(result.tensor[..., first, second], 1 / 16)
    check(result.error[..., axis], 0)


def test_opposite_shear_same_trace(dtype):
    data = case(dtype, 2)
    data['membership'][:, 2:] = False
    data['position'][:, :2] = [[[1, 1, 0], [-1, -1, 0]], [[1, -1, 0], [-1, 1, 0]]]
    data['target'][:] = np.diag([1, 1, 0])
    data['velocity'][:] = [2, -1, 0.5]
    data['compliance'] = np.full((2, 1, 6), 0.25, dtype=dtype)
    initial = run(dict(data, iterations=0))
    np.testing.assert_array_equal(initial.tensor.trace(axis1=-2, axis2=-1), 2)
    np.testing.assert_array_equal(initial.error[:, 0, 3], [1, -1])
    result = run(data)
    check(result.multiplier[:, 0, 3], [-0.75, 0.75])
    check(result.center[:, 0], [1, -0.5, 0.25])
    check(result.position[:, :2], data['position'][:, :2] * 0.875 + [1, -0.5, 0.25])


@pytest.mark.parametrize('alpha', [0, 1])
def test_shared_line_with_anchor(dtype, alpha):
    data = case(dtype, regions=2)
    data['membership'][:] = False
    data['membership'][0, :2] = data['membership'][1, 1:3] = True
    data['position'][0, :3] = [[0, 0, 0], [2, 0, 0], [4, 0, 0]]
    data['fixed'][0, 0] = True
    data['target'][:] = 0
    data['target'][0, :, 0, 0] = [1.25, 1]
    data['compliance'] = np.zeros((1, 2, 6), dtype=dtype)
    data['compliance'][0, 1, 0] = alpha / 4
    result = run(data)
    outer = 0.25 / (1 + alpha)
    check(result.multiplier[0, :, 0], [0.25 + outer, outer])
    check(result.position[0, :3, 0], [0, 2.25, 4 + outer])
    check(result.velocity[0, :3, 0], [0, 0.5, 2 * outer])
    np.testing.assert_array_equal(result.position[0, 0], 0)


def moments(points, masses, frame):
    center = np.average(points, weights=masses, axis=0)
    local = (points - center) @ frame
    return center, np.average(local[:, :, None] * local[:, None, :], weights=masses, axis=0)


def test_finite_difference(dtype):
    data = case(dtype, regions=2)
    data['iterations'] = 0
    data['membership'][1, [0, 2, 6]] = [False, False, True]
    data['mass'][0] = [1, 4, 2, 3, 1, 5, 2]
    data['fixed'][0, 3] = True
    data['frame'][0, 1] = [[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]
    data['position'][0, 2] += [0.25, 0.125, 0.5]
    result = run(data)
    np.testing.assert_array_equal(result.position, data['position'])
    for region, members in enumerate(data['membership']):
        points = data['position'][0].astype(float)
        masses = data['mass'][0, members].astype(float)
        frame = data['frame'][0, region].astype(float)
        center, tensor = moments(points[members], masses, frame)
        check(result.center[0, region], center)
        check(result.tensor[0, region], tensor)
        for node, coord in np.ndindex(points.shape):
            delta = np.zeros_like(points)
            delta[node, coord] = 1
            plus = moments((points + delta)[members], masses, frame)[1]
            minus = moments((points - delta)[members], masses, frame)[1]
            check(result.gradient[0, region, :, node, coord], [(plus - minus)[pair] / 2 for pair in COMPONENTS])


def reference(data, env):
    original, velocity, acceleration, frame, mass, target = (
        data[key][env].astype(float) for key in ('position', 'velocity', 'acceleration', 'frame', 'mass', 'target'))
    movable = ~data['fixed'][env]
    weight = np.repeat(movable / mass, 3)
    timestep = data['timestep']
    predicted = original + movable[:, None] * timestep * (velocity + timestep * acceleration)
    points = predicted.copy()
    alpha = np.zeros(6 * len(frame))
    if 'compliance' in data:
        alpha = data['compliance'][env].astype(float).ravel() / timestep**2
    multiplier = np.zeros_like(alpha)
    for _ in range(data['iterations']):
        rows, errors = [], []
        for region, members in enumerate(data['membership']):
            fractions = mass * members / mass[members].sum()
            scatter = np.diag(fractions) - np.outer(fractions, fractions)
            local = points @ frame[region]
            residual = local.T @ scatter @ local - target[region]
            for first, second in COMPONENTS:
                basis = np.zeros((3, 3))
                basis[first, second] = 1
                rows.append((scatter @ local @ (basis + basis.T) @ frame[region].T).ravel())
                errors.append(residual[first, second])
        jacobian = np.array(rows)
        system = jacobian @ np.diag(weight) @ jacobian.T + np.diag(alpha)
        change = np.linalg.solve(system, -np.array(errors) - alpha * multiplier)
        multiplier += change
        points += (weight * (jacobian.T @ change)).reshape(points.shape)
    return predicted, points, (points - original) / timestep, multiplier.reshape(-1, 6)


@pytest.mark.parametrize(('count', 'iterations'), [(1, 0), (7, 1), (129, 4)])
def test_joint_shared(dtype, count, iterations):
    data = case(dtype, count, 2)
    data['iterations'] = iterations
    data['membership'][1, [1, 6]] = [False, True]
    data['frame'][:, 1] = [[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]]
    data['fixed'][::2, 0] = True
    rng = np.random.default_rng(48)
    data['mass'][:] = rng.uniform(0.75, 2, data['mass'].shape)
    data['compliance'] = rng.uniform(0.125, 0.5, (count, 2, 6)).astype(dtype)
    for key in ('velocity', 'acceleration'):
        data[key][:] = rng.uniform(-0.25, 0.25, data[key].shape)
    result = run(data)
    expected = [reference(data, env) for env in range(count)]
    for field, values in zip((result.predicted_position, result.position, result.velocity, result.multiplier),
                             zip(*expected, strict=True), strict=True):
        check(field, values)
    fixed = data['fixed']
    np.testing.assert_array_equal(result.position[fixed], data['position'][fixed])
    np.testing.assert_array_equal(result.velocity[fixed], 0)
    for env, (_, points, _, _) in enumerate(expected):
        for region, members in enumerate(data['membership']):
            center, tensor = moments(points[members], data['mass'][env, members].astype(float),
                                     data['frame'][env, region].astype(float))
            check(result.center[env, region], center)
            check(result.tensor[env, region], tensor)
            check(result.error[env, region], [(tensor - data['target'][env, region])[pair] for pair in COMPONENTS])


def test_rigid_joint(dtype):
    data = case(dtype)
    data['position'][0, 0, 1] = 0.25
    data['mass'][0, 2] = 1.5
    data['fixed'][0, 3] = True
    result = run(data)
    _, points, speed, multiplier = reference(data, 0)
    check(result.position[0], points)
    check(result.velocity[0], speed)
    check(result.multiplier[0], multiplier)


def test_material_rotation_translation(dtype):
    data = case(dtype, 2)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=dtype)
    shift = np.array([2, -1, 4], dtype=dtype)
    data['frame'][1, 0] = rotation
    data['position'][0, 0, 1] = 0.5
    data['position'][1] = data['position'][0] @ rotation.T + shift
    data['target'][:] = [[0.25, 0, 0.125], [0, 0.5, 0], [0.125, 0, 0.375]]
    data['compliance'] = np.full((2, 1, 6), 0.25, dtype=dtype)
    result = run(data)
    check(result.position[1], result.position[0].astype(float) @ rotation.T + shift)
    check(result.velocity[1], result.velocity[0] @ rotation.T)
    check(result.multiplier[1], result.multiplier[0])
    check(result.tensor[1], result.tensor[0])


def test_duplicate_line_minimum_norm(dtype):
    data = case(dtype, regions=2)
    data['membership'][:, [1, 2, 4, 5]] = False
    data['target'][:] = np.diag([0.5, 1, 1])
    result = run(data)
    check(result.multiplier, [-0.125, 0, 0, 0, 0, 0])
    check(result.position[0, [0, 3]], [[0.75, 0, 0], [-0.75, 0, 0]])
    check(result.error, [0.0625, -1, -1, 0, 0, 0])


@pytest.mark.parametrize('soft', [False, True])
def test_inactive_padding(dtype, soft):
    data = case(dtype, regions=3)
    data['fixed'][0, :2] = True
    data['membership'][:] = False
    data['membership'][0, :2] = True
    data['membership'][1, 2:4] = True
    data['position'][0, 3] = data['position'][0, 2]
    data['membership'][2, 6] = True
    data['valid'][0, 6] = False
    data['mass'][0, 6] = data['position'][0, 6] = np.nan
    data['target'][0, 2] = data['frame'][0, 2] = np.nan
    if soft:
        data['compliance'] = np.ones((1, 3, 6), dtype=dtype)
    result = run(data)
    np.testing.assert_array_equal(result.position[0, :6], data['position'][0, :6])
    np.testing.assert_array_equal(result.position[0, 6], 0)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    for field in (result.center, result.tensor, result.error, result.gradient):
        np.testing.assert_array_equal(field[0, 2], 0)


@pytest.mark.parametrize('key', ['mass', 'frame', 'target', 'compliance'])
def test_invalid_parameters(dtype, key):
    data = case(dtype)
    data['compliance'] = np.zeros((1, 1, 6), dtype=dtype)
    data[key].flat[1] = -1
    with pytest.raises(ValueError):
        run(data)


CASES = ('prediction', 'equal_trace', 'shear', 'frame', 'anchor', 'duplicate', 'inactive', 'shared')


def _case(name):
    count = {'prediction': 1, 'shared': 129, 'anchor': 1}.get(name, 7)
    regions = 2 if name in ('anchor', 'duplicate', 'shared', 'inactive') else 1
    points = np.vstack((np.eye(3), -np.eye(3))).astype(np.float32)
    position = np.tile(points, (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.ones((count, 6), np.float32)
    valid = np.ones_like(mass, bool)
    fixed = np.zeros_like(valid)
    membership = np.ones((regions, 6), bool)
    frame = np.tile(np.eye(3, dtype=np.float32), (count, regions, 1, 1))
    target = frame * np.float32(0.25)
    compliance = np.full((count, regions, 6), 0.25, np.float32)
    iterations = 1
    if name == 'prediction':
        iterations = 0
        velocity[:] = [0.25, -0.5, 0.125]
        acceleration[:] = [-0.5, 0.25, 0.125]
        fixed[:, 2] = True
        mass[:] = [1, 2, 3, 4, 2, 1]
    elif name == 'equal_trace':
        membership[:, 2:] = False
        position[:, :2] = [[1, 1, 0], [-1, -1, 0]]
        position[1::2, :2, 1] *= -1
        target[:] = np.diag([1, 1, 0])
    elif name == 'shear':
        position[:, 0, 1] = 0.5
        target[:, 0, 0, 1] = target[:, 0, 1, 0] = np.arange(count) / 32
    elif name == 'frame':
        frame[1::2] = [[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]
        position[:, 0, 2] = 0.375
        target[:, 0, 0, 0] = 0.5
        iterations = 3
    elif name == 'anchor':
        membership[:] = False
        membership[0, :2] = membership[1, 1:3] = True
        position[:, :3] = [[0, 0, 0], [2, 0, 0], [4, 0, 0]]
        fixed[:, 0] = True
        target[:] = compliance[:] = 0
        target[:, :, 0, 0] = [1.25, 1]
    elif name == 'duplicate':
        membership[:, [1, 2, 4, 5]] = False
        compliance[:] = 0
        target[:] = np.diag([0.5, 1, 1])
    elif name == 'inactive':
        membership[:] = False
        membership[0, :2] = membership[1, 4:] = True
        fixed[::2, :2] = True
        position[1::2, 1] = position[1::2, 0]
        valid[:, 4:] = False
        mass[:, 4:] = position[:, 4:] = np.nan
        frame[:, 1] = target[:, 1] = compliance[:, 1] = np.nan
    elif name == 'shared':
        rng = np.random.default_rng(148)
        membership[0, 5] = membership[1, 1] = False
        frame[:, 1] = [[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]]
        fixed[::2, 0] = True
        mass[:] = rng.uniform(0.75, 2, mass.shape)
        compliance[:] = rng.uniform(0.125, 0.5, compliance.shape)
        velocity[:] = rng.uniform(-0.25, 0.25, velocity.shape)
        acceleration[:] = rng.uniform(-0.25, 0.25, acceleration.shape)
        iterations = 4
    return dict(timestep=0.5, position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                membership=membership, fixed=fixed, valid=valid, frame=frame, target=target,
                iterations=iterations, compliance=compliance)


def _run(name, folder=None):
    from neuron_sim.pbd.shape.pbd_inertia_shape.kernel import BINDING, build
    from neuron_sim.runtime.conv import CAPACITY

    data = _case(name)
    expected = pbd_inertia_shape(**data)
    count, particles = data['mass'].shape
    membership = data['membership']
    kernel = build(particles, len(membership), data['timestep'], data['iterations'])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batch = SimpleNamespace(nenv=count, **data)
    batch.membership = np.broadcast_to(membership, (count, *membership.shape))
    results = []
    for index, args in enumerate(kernel.batches(batch)):
        if folder is None:
            tiles = kernel.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            art = folder / str(index)
            art.mkdir()
            neff, tiles = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(art), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        results.append(tiles)
    assert len(results) == (count + 127) // 128
    dynamic = data['valid'] & ~data['fixed']
    occupied = (data['valid'][:, None] & membership).any(axis=2)
    responsive = np.any((expected.gradient != 0) & dynamic[:, None, None, :, None], axis=(2, 3, 4))
    references = (*expected, dynamic, occupied, responsive)
    actual = {}
    for field, parts, reference in zip(BINDING.writes, zip(*results, strict=True), references, strict=True):
        values = np.concatenate(parts)[:count].reshape(reference.shape)
        actual[field] = values
        if reference.dtype == bool:
            np.testing.assert_array_equal(values, reference.astype(np.int32), strict=True, err_msg=field)
        else:
            assert values.dtype == reference.dtype == np.float32
            ratio = np.abs(values.astype(float) - reference) / ((1 + np.abs(reference.astype(float))) * 2.**-19)
            assert ratio.max() <= 1, (field, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
    for field, reference in zip(BINDING.writes[:3], expected[:3], strict=True):
        np.testing.assert_array_equal(actual[field][~dynamic], reference[~dynamic], strict=True)
    if name == 'inactive':
        for field, reference in zip(BINDING.writes[:8], expected, strict=True):
            np.testing.assert_array_equal(actual[field], reference, strict=True)
    if name == 'shear':
        change = actual['multiplier'][-1, 0] - actual['multiplier'][0, 0]
        assert change[3] > 0 and change[0] != 0 and change[1] != 0
    if name == 'equal_trace':
        assert actual['multiplier'][0, 0, 3] < 0 < actual['multiplier'][1, 0, 3]
    if name == 'anchor':
        assert actual['multiplier'][0, 1, 0] > 0
    if name == 'duplicate':
        np.testing.assert_array_equal(actual['multiplier'][:, :, 1:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    _run(name)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path):
    _run(name, tmp_path)
