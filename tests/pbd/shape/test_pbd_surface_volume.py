"""Closed forms, coordinate differences and scalar replay for closed surfaces, then the kernel.

The kernel cases cross-check resident geometry, component projection and recovery on both simulators.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_surface_volume.reference import _surface_geometry, pbd_surface_volume
from tests.support import compiled

TETRA = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
SHELL = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
BOX = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7]])
DENT = np.vstack((CUBE, [.5, .5, .5]))
FACES = np.vstack((BOX[:-2], [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, reference):
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    assert np.all(error <= bound), np.max(error / bound)


def _six_volume(points, faces):
    total = 0.
    for first, second, third in faces:
        left, right, top = points[[first, second, third]]
        area = ((right[0] - left[0]) * (top[1] - left[1])
                - (right[1] - left[1]) * (top[0] - left[0]))
        total += area * (left[2] + right[2] + top[2])
    return total


@pytest.mark.parametrize('points,faces,volume', [(TETRA, SHELL, 1/6), (CUBE, BOX, 1), (DENT, FACES, 5/6)])
@pytest.mark.parametrize('sign', [1, -1])
def test_geometry(dtype, points, faces, volume, sign):
    faces = faces[:, ::sign]
    transformed = points @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) * 2 + [7, -4, 2]
    batch = np.stack((points, transformed)).astype(dtype)
    measured, gradient = _surface_geometry(batch, faces)
    assert measured.dtype == gradient.dtype == dtype
    np.testing.assert_array_equal(measured, np.array([volume, volume * 8], dtype) * sign)
    difference = np.empty_like(batch, dtype=np.float64)
    for env, node, axis in np.ndindex(batch.shape):
        sample = batch[env].astype(np.float64)
        sample[node, axis] += .5
        plus = _six_volume(sample, faces)
        sample[node, axis] -= 1
        difference[env, node, axis] = (plus - _six_volume(sample, faces)) / 6
    _reference_check(gradient, difference)


def _case(dtype, count=1):
    position = np.tile(DENT.astype(dtype), (count, 1, 1))
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), triangles=FACES.copy(),
                face_component=np.zeros(len(FACES), int),
                rest_volume=np.ones((count, 1), dtype), compliance=np.zeros((count, 1), dtype),
                constraint_valid=np.ones((count, 1), bool), iterations=1)


@pytest.mark.parametrize('transformed', [False, True])
def test_global_dent(dtype, transformed):
    inputs = _case(dtype)
    inputs['inv_mass'].fill(0)
    inputs['inv_mass'][0, [0, 8]] = [2, 1]
    expected = DENT[None].copy()
    response = 2 * (1/6**2 + 2/3**2) + 1/3**2
    change = (1/6) / response
    expected[0, 0] += 2 * change * np.array([-1/6, -1/3, -1/3])
    expected[0, 8, 2] += change / 3
    if transformed:
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype)
        offset = np.array([2, 1, -1], dtype)
        inputs['position'] = inputs['position'] @ rotation + offset
        expected = expected @ rotation + offset
    result = pbd_surface_volume(**inputs)
    _reference_check(result.multiplier, np.array([[change]]))
    _reference_check(result.position, expected)
    _reference_check(result.velocity, 2 * (expected - inputs['position']))


def _scalar(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
            triangles, face_component, valid, constraint_valid, iterations):
    step = float(timestep)
    predicted = np.zeros_like(position, dtype=float)
    final = np.zeros_like(predicted)
    speed = np.zeros_like(predicted)
    tension = np.zeros_like(rest_volume, dtype=float)
    for env, start in enumerate(position.astype(float)):
        moving = np.flatnonzero(valid[env] & (inv_mass[env] > 0))
        points = final[env]
        points[valid[env]] = start[valid[env]]
        for node in moving:
            points[node] += step * (velocity[env, node].astype(float) + step * acceleration[env, node].astype(float))
        predicted[env] = points
        for _ in range(iterations):
            for component in np.flatnonzero(constraint_valid[env]):
                faces = triangles[face_component == component]
                if not valid[env, faces].all():
                    continue
                gradient = np.zeros_like(points)
                for face in faces:
                    for corner, node in enumerate(face):
                        left = points[face[(corner + 1) % 3]]
                        right = points[face[(corner + 2) % 3]]
                        for axis in range(3):
                            row, col = (axis + 1) % 3, (axis + 2) % 3
                            gradient[node, axis] += left[row] * right[col] - left[col] * right[row]
                gradient /= 6
                mass = inv_mass[env]
                response = sum(mass[node] * value**2 for node in moving for value in gradient[node])
                if response == 0:
                    continue
                alpha = float(compliance[env, component]) / step**2
                residual = _six_volume(points, faces) / 6 - rest_volume[env, component]
                pull = (residual - alpha * tension[env, component]) / (response + alpha)
                tension[env, component] += pull
                for node in moving:
                    points[node] -= mass[node] * pull * gradient[node]
        speed[env, moving] = (points[moving] - start[moving]) / step
    return predicted, final, speed, -tension


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 0), (7, 4), (129, 5)])
def test_independent_components(dtype, count, rounds):
    inputs = _case(dtype, count)
    points = np.vstack((DENT, TETRA + [2, 0, 0])).astype(dtype)
    position = np.tile(points, (count, 1, 1))
    order = np.arange(len(FACES) + len(SHELL))[::-1]
    rng = np.random.default_rng(42)
    inputs.update(position=position, velocity=rng.integers(-4, 5, position.shape).astype(dtype) / 32,
                  acceleration=rng.integers(-4, 5, position.shape).astype(dtype) / 16,
                  inv_mass=rng.integers(1, 5, position.shape[:2]).astype(dtype) / 2,
                  valid=np.ones(position.shape[:2], bool), triangles=np.vstack((FACES, SHELL[:, ::-1] + 9))[order],
                  face_component=np.repeat([0, 1], [len(FACES), len(SHELL)])[order],
                  rest_volume=np.tile(np.array([1, -.125], dtype), (count, 1)),
                  compliance=np.tile(np.array([0, .0625], dtype), (count, 1)),
                  constraint_valid=np.ones((count, 2), bool), iterations=rounds)
    inputs['inv_mass'][:, 3] = 0
    inputs['valid'][1::5, 8] = False
    inputs['constraint_valid'][2::4, 1] = False
    inputs['rest_volume'][2::4, 1] = np.nan
    inputs['compliance'][1::5, 0] = np.nan
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _scalar(**inputs)
        result = pbd_surface_volume(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        _reference_check(actual, reference)
    np.testing.assert_array_equal(result.predicted_position, expected[0])
    np.testing.assert_array_equal(result.position[:, 3], position[:, 3])
    np.testing.assert_array_equal(result.velocity[:, 3], 0)
    for output, reference in ((result.position, expected[1]), (result.velocity, expected[2])):
        np.testing.assert_array_equal(output[1::5, :9], reference[1::5, :9])
        np.testing.assert_array_equal(output[2::4, 9:], reference[2::4, 9:])
    np.testing.assert_array_equal(result.multiplier[expected[3] == 0], 0)
    if rounds == 0:
        np.testing.assert_array_equal(result.position, expected[0])
        np.testing.assert_array_equal(result.velocity, expected[2])


@pytest.mark.parametrize('mode', ['fixed', 'collinear', 'disabled', 'empty', 'satisfied'])
def test_no_response(dtype, mode):
    inputs = _case(dtype)
    inputs['iterations'] = 3
    inputs['compliance'].fill(.25)
    if mode == 'fixed':
        inputs['inv_mass'].fill(0)
        inputs['velocity'].fill(1)
    elif mode == 'collinear':
        inputs['position'][..., 1:] = 0
    elif mode == 'disabled':
        inputs['constraint_valid'].fill(False)
        inputs['compliance'].fill(np.nan)
    elif mode == 'empty':
        inputs['triangles'] = np.empty((0, 3), int)
        inputs['face_component'] = np.empty(0, int)
    else:
        inputs['rest_volume'].fill(5/6)
    with np.errstate(all='raise'):
        result = pbd_surface_volume(**inputs)
    np.testing.assert_array_equal(result.position, inputs['position'], strict=True)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)


def _inputs(case, count, rounds):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    ids = np.zeros(len(faces), int)
    targets = [.24]
    if case == 'pyramid':
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.4, .6, 1.2]], np.float32)
        faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        ids = np.zeros(len(faces), int)
    if case in ('mixed', 'tail', 'interleaved', 'moving_collapsed'):
        points = np.vstack((points, points + [2, -1, 0])).astype(np.float32)
        faces = np.stack((faces, faces[:, ::-1] + 4), axis=1).reshape(-1, 3)
        ids = np.arange(len(faces)) % 2
        targets.append(-.12)
    if case == 'negative':
        faces = faces[:, ::-1]
        targets = [-.21]
    position = np.tile(points, (count, 1, 1))
    rng = np.random.default_rng(116 + count)
    velocity, acceleration = rng.uniform(-.12, .12, (2, *position.shape)).astype(np.float32)
    mass = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    valid = np.ones_like(mass, bool)
    rest = np.tile(np.array(targets, np.float32), (count, 1))
    softness = np.full_like(rest, .0125)
    enabled = np.ones_like(rest, bool)
    if case in ('rigid', 'anchored', 'analytic'):
        softness.fill(0)
    if case in ('analytic', 'anchored'):
        mass[:, :3] = 0
    if case == 'analytic':
        velocity.fill(0)
        acceleration.fill(0)
        mass[:, 3] = 1
        rest.fill(.25)
    if case == 'fixed':
        mass.fill(0)
        position[:, 0, 0] = -0.
    if case == 'collapsed':
        position.fill(.5)
        velocity.fill(0)
        acceleration.fill(0)
    if case == 'moving_collapsed':
        position[:, :4] = .5
        velocity[:, :4] = velocity[:, :1]
        acceleration[:, :4] = acceleration[:, :1]
        softness[:, 0] = 0
    if case == 'disabled':
        enabled.fill(False)
        softness.fill(np.nan)
        rest.fill(np.nan)
    if case in ('mixed', 'tail', 'padding'):
        valid[::3, 1] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
        enabled[1::3, -1] = False
        mass[2::3, 0] = 0
        rest[-1, -1] *= 1.5
    if case == 'translated':
        position += [1, -1, 2]
    return dict(timestep=np.float32(.3 if case == 'decimal' else .5),
                position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, rest_volume=rest, compliance=softness, triangles=faces, face_component=ids,
                valid=valid, constraint_valid=enabled, iterations=rounds)


def _reference(data):
    step = pbd_surface_volume(**data)
    volume = np.zeros_like(step.multiplier)
    response = np.zeros_like(volume)
    gradient = np.zeros_like(step.position)
    if data['iterations']:
        before = pbd_surface_volume(**dict(data, iterations=data['iterations'] - 1)).position
        for component in np.unique(data['face_component']):
            faces = data['triangles'][data['face_component'] == component]
            nodes, indices = np.unique(faces, return_inverse=True)
            volume[:, component], local = _surface_geometry(before[:, nodes], indices.reshape(faces.shape))
            gradient[:, nodes] = local
            active = data['constraint_valid'][:, component] & data['valid'][:, nodes].all(axis=1)
            weights = data['inv_mass'][active][:, nodes]
            response[active, component] = np.sum(weights * np.sum(local[active] ** 2, axis=-1), axis=1)
    return *step, volume, gradient, response


def _run(data, level, folder):
    from neuron_sim.pbd.shape.pbd_surface_volume import kernel as surface

    count, particles = data['valid'].shape
    model = surface.SurfaceModel(particles, data['rest_volume'].shape[1], data['triangles'],
                                 data['face_component'], data['iterations'])
    kernel = surface.build(model)
    args = SimpleNamespace(**data, nenv=count, original_position=data['position'], initial_velocity=data['velocity'])
    args.timestep = np.broadcast_to(data['timestep'], (count, 3))
    batches = []
    for index, inputs in enumerate(kernel.batches(args)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*inputs)
        else:
            tools = compiled.namespace()
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, outputs = tools['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(path),
                                                   simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = tools['instruction_counts'](path)
            assert sum(counts.values()) > 0
        assert len(outputs) == 7
        for name, tile in zip(kernel.writes, outputs, strict=True):
            vector = name in ('predicted_position', 'position', 'velocity', 'gradient')
            shape = data['position'].shape[1:] if vector else (model.components, 1)
            assert tile.shape == (128, 1, *shape) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    return tuple(np.concatenate(parts)[:count, 0].reshape(count, -1) if parts[0].shape[-1] == 1
                 else np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True))


def _kernel_check(data, actual):
    from neuron_sim.pbd.shape.pbd_surface_volume import kernel as surface

    reference = _reference(data)
    for name, got, expected in zip(surface.BINDING.writes, actual, reference, strict=True):
        assert got.shape == expected.shape and got.dtype == expected.dtype
        error = np.abs(got.astype(np.float64) - expected)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected.astype(np.float64))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], expected[worst])
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for got, expected in zip(actual[:3], reference[:3], strict=True):
        np.testing.assert_array_equal(got[fixed].view(np.uint32), expected[fixed].view(np.uint32))
    for component in np.unique(data['face_component']):
        nodes = np.unique(data['triangles'][data['face_component'] == component])
        idle = reference[6][:, component] == 0
        for index in (3, 6):
            np.testing.assert_array_equal(actual[index][idle, component].view(np.uint32),
                                          reference[index][idle, component].view(np.uint32))
        for index in (0, 1, 2):
            np.testing.assert_array_equal(actual[index][idle][:, nodes].view(np.uint32),
                                          reference[index][idle][:, nodes].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,rounds', [
    ('analytic', 1, 1), ('rigid', 7, 2), ('anchored', 7, 3), ('soft', 7, 4),
    ('negative', 1, 2), ('translated', 7, 1), ('pyramid', 7, 3), ('interleaved', 7, 2),
    ('fixed', 1, 2), ('collapsed', 7, 2), ('disabled', 7, 1), ('padding', 7, 2),
    ('mixed', 7, 3), ('tail', 129, 2), ('free', 7, 0), ('continuous', 7, 3),
    ('decimal', 7, 2), ('moving_collapsed', 7, 3),
])
def test_surface(level, case, count, rounds, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _inputs(case, count, rounds)
    for frame in range(3 if case == 'continuous' else 1):
        actual = _run(data, level, tmp_path / str(frame))
        _kernel_check(data, actual)
        if case == 'analytic':
            np.testing.assert_allclose(actual[1][0, 3, 2], 1.5, rtol=16 * np.finfo(np.float32).eps)
        if case == 'moving_collapsed':
            assert np.all(actual[6][:, 0] == 0) and np.all(actual[3][:, 1] != 0)
            assert np.any(actual[2][:, :4] != 0)
        data.update(position=actual[1], velocity=actual[2])


@pytest.mark.simulator
def test_nki_public_step():
    from neuron_sim.pbd.shape.pbd_surface_volume import kernel as surface

    data = _inputs('tail', 129, 2)
    actual = surface.pbd_surface_volume(**data)
    for got, expected in zip(actual, pbd_surface_volume(**data), strict=True):
        assert np.max(np.abs(got - expected) / (1 + np.abs(expected))) <= 16 * np.finfo(np.float32).eps
