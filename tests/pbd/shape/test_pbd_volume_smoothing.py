"""Independent one-ring sums and oriented tetrahedra for volume smoothing, then the kernel.

The kernel cases make full-frame comparisons for both NKI and compiled trn2 execution.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_volume_smoothing.reference import pbd_volume_smoothing
from neuron_sim.pbd.shape.pbd_volume_smoothing.reference import pbd_volume_smoothing as reference

OCT = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
FACES = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
                  [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    position = np.tile(OCT.astype(dtype), (count, 1, 1))
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), triangles=FACES.copy(),
                face_valid=np.ones((count, 8), bool), face_component=np.zeros(8, int),
                rest_volume=np.full((count, 1), 4/3, dtype), compliance=np.zeros((count, 1), dtype), iterations=1)


def _reference_check(actual, expected):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), np.max(error / bound)


def _geometry(points, faces):
    corners = points[faces]
    volume = np.linalg.det(corners).sum() / 6
    gradient = np.zeros_like(points)
    for axis in range(3):
        left = corners[:, :, (axis + 1) % 3]
        right = corners[:, :, (axis + 2) % 3]
        for corner in range(3):
            next_id, last_id = (corner + 1) % 3, (corner + 2) % 3
            minor = left[:, next_id] * right[:, last_id] - left[:, last_id] * right[:, next_id]
            np.add.at(gradient[:, axis], faces[:, corner], minor / 6)
    return volume, gradient


def _replay(points, faces, mass_inv, alpha, target, rounds):
    rings = [set() for _ in points]
    for face in faces:
        for node in face:
            rings[node].update(set(face) - {node})
    history = np.zeros(len(points))
    total = 0.
    for _ in range(rounds):
        before = points.copy()
        _, gradient = _geometry(before, faces)
        for node, ring in enumerate(rings):
            weight = mass_inv[node]
            if weight == 0:
                continue
            normal = gradient[node] / np.linalg.norm(gradient[node])
            offset = sum(before[other] for other in ring) / len(ring) - before[node]
            residual = normal @ offset / 4 - alpha * history[node]
            history[node] += residual / (weight + alpha)
            points[node] += normal * (weight * residual / (weight + alpha))
        for _ in range(6):
            volume, gradient = _geometry(points, faces)
            direction = mass_inv[:, None] * gradient
            change = (target - volume) / np.vdot(direction, gradient)
            total += change
            points += change * direction
    return points, _geometry(points, faces)[0], total


@pytest.mark.parametrize('count,rounds', [(1, 0), (1, 1), (7, 4), (129, 2)])
def test_reference_perturbed_shell(dtype, count, rounds):
    data = _case(dtype, count)
    rng = np.random.default_rng(62)
    data['iterations'] = rounds
    data['position'][:, 4] += [.25, -.125, .375]
    data['velocity'][:] = rng.uniform(-.12, .12, data['position'].shape)
    data['acceleration'][:] = rng.uniform(-.25, .25, data['position'].shape)
    data['inv_mass'][:] = rng.uniform(.5, 2, (count, 6))
    data['inv_mass'][:, 2] = 0
    data['compliance'][:, 0] = np.linspace(0, .5, count)
    data['rest_volume'][:, 0] = np.linspace(1.25, 1.5, count)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = pbd_volume_smoothing(**data)
    assert all(field.dtype == dtype for field in result)
    original = data['position'].astype(float)
    step = float(data['timestep'])
    predicted = original + step * (data['velocity'].astype(float) + step * data['acceleration'].astype(float))
    predicted[:, 2] = original[:, 2]
    _reference_check(result.predicted_position, predicted)
    for row in range(count):
        final, volume, correction = _replay(predicted[row].copy(), FACES, data['inv_mass'][row].astype(float),
                                            float(data['compliance'][row, 0]) / step**2,
                                            float(data['rest_volume'][row, 0]), rounds)
        _reference_check(result.position[row], final)
        _reference_check(result.velocity[row], (final - original[row]) / step)
        _reference_check(result.volume[row], np.array([volume]))
        _reference_check(result.correction[row], np.array([correction]))
    assert result.position[:, 2].tobytes() == data['position'][:, 2].tobytes()
    assert not result.velocity[:, 2].any()
    if rounds:
        _reference_check(result.volume, data['rest_volume'].astype(float))
    else:
        np.testing.assert_array_equal(result.position, result.predicted_position)
        assert not result.correction.any()


def test_unequal_ring_sizes(dtype):
    data = _case(dtype)
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 0, 4], [1, 0, 5], [2, 1, 5], [0, 2, 5]])
    data['triangles'] = faces
    data['face_component'] = np.zeros(6, int)
    data['face_valid'] = np.ones((1, 6), bool)
    data['position'][0, :3] = [[1, -1, 0], [0, 1, 0], [-1, -1, 0]]
    data['position'][0, 4] = [.25, 0, 1.5]
    data['iterations'] = 3
    data['compliance'].fill(.125)
    data['rest_volume'].fill(5/3)
    result = pbd_volume_smoothing(**data)
    nodes = [0, 1, 2, 4, 5]
    expected, volume, correction = _replay(data['position'][0, nodes].astype(float),
                                            np.searchsorted(nodes, faces), np.ones(5), .5,
                                            float(data['rest_volume'][0, 0]), 3)
    _reference_check(result.position[0, nodes], expected)
    _reference_check(result.volume, np.array([[volume]]))
    _reference_check(result.correction, np.array([[correction]]))
    np.testing.assert_array_equal(result.position[0, 3], data['position'][0, 3])


@pytest.mark.parametrize('sign', [1, -1])
def test_restoration_required(dtype, sign):
    data = _case(dtype)
    data['triangles'] = FACES[:, ::sign]
    data['rest_volume'] *= sign
    result = pbd_volume_smoothing(**data)
    shrunk = OCT * .75
    assert sign * _geometry(shrunk, data['triangles'])[0] < 1
    _reference_check(result.position, OCT[None].astype(float))
    _reference_check(result.volume, np.array([[sign * 4/3]]))
    assert sign * result.correction[0, 0] > 0


@pytest.mark.parametrize('softness', [0., .125, 1.])
def test_single_movable_tip(dtype, softness):
    data = _case(dtype)
    data['position'][0, 4] = [.375, 0, 1.5]
    data['inv_mass'].fill(0)
    data['inv_mass'][0, 4] = 2
    data['compliance'].fill(softness)
    result = pbd_volume_smoothing(**data)
    expected = data['position'].astype(float)
    expected[0, 4, 2] = 1
    _reference_check(result.position, expected)
    smoothed_height = 1.5 * (1 - .25 * 2 / (2 + 4 * softness))
    _reference_check(result.correction, np.array([[(1 - smoothed_height) / (2 * 2/3)]]))
    _reference_check(result.velocity, (expected - data['position']) * 2)


def test_disjoint_opposite_shells(dtype):
    data = _case(dtype, 2)
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'face_valid'):
        data[name] = np.concatenate([data[name], data[name]], axis=1)
    data['position'][:, 6:] += [3, -1, 0]
    data['triangles'] = np.vstack((FACES, FACES[:, ::-1] + 6))
    data['face_component'] = np.repeat([0, 1], 8)
    data['rest_volume'] = np.array([[1, -1.5], [1.5, np.nan]], dtype)
    data['compliance'] = np.array([[0, .25], [.5, np.nan]], dtype)
    data['face_valid'][1, 8:] = False
    result = pbd_volume_smoothing(**data)
    _reference_check(result.volume, np.array([[1, -1.5], [1.5, 0]]))
    for row, component, size in [(0, 0, 1), (0, 1, 1.5), (1, 0, 1.5)]:
        center = np.array([3, -1, 0]) * component
        _reference_check(result.position[row, 6*component:6*component+6], center + OCT * np.cbrt(size * .75))
    assert result.correction[0, 0] > 0 > result.correction[0, 1]
    assert result.correction[1, 1] == 0
    np.testing.assert_array_equal(result.position[1, 6:], data['position'][1, 6:])


def test_invalid_faces_and_padding(dtype):
    data = _case(dtype, 3)
    data['triangles'] = np.vstack((FACES, [0, 1, 2], [1, 1, 4], [0, 2, 6]))
    data['face_component'] = np.zeros(11, int)
    data['face_valid'] = np.ones((3, 11), bool)
    data['face_valid'][:, 8] = False
    data['face_valid'][2, 0] = False
    for name in ('position', 'velocity', 'acceleration'):
        data[name] = np.pad(data[name], ((0, 0), (0, 1), (0, 0)))
    data['valid'] = np.ones((3, 7), bool)
    data['valid'][1, 6] = False
    data['position'][1, 6] = np.nan
    data['inv_mass'] = np.ones((3, 7), dtype)
    data['inv_mass'][1, 6] = np.nan
    data['rest_volume'].fill(1)
    result = pbd_volume_smoothing(**data)
    _reference_check(result.volume, np.array([[1.], [1.], [0.]]))
    _reference_check(result.position[:2, :6], np.tile(OCT * np.cbrt(.75), (2, 1, 1)))
    assert not result.position[:, 6].any() and not result.velocity[:, 6].any()
    np.testing.assert_array_equal(result.position[2], data['position'][2])
    assert result.correction[2, 0] == 0


@pytest.mark.parametrize('mode', ['fixed', 'empty', 'collapsed'])
def test_no_response(dtype, mode):
    data = _case(dtype)
    data['rest_volume'].fill(2)
    if mode == 'fixed':
        data['inv_mass'].fill(0)
        data['velocity'].fill(1)
    elif mode == 'collapsed':
        data['position'].fill(1)
    else:
        data['triangles'] = FACES[:0]
        data['face_component'] = np.empty(0, int)
        data['face_valid'] = np.empty((1, 0), bool)
    result = pbd_volume_smoothing(**data)
    assert result.position.tobytes() == data['position'].tobytes()
    assert not result.velocity.any() and not result.correction.any()
    np.testing.assert_array_equal(result.volume, np.array([[4/3 if mode == 'fixed' else 0]], dtype))


def _kernel_check(data, result):
    expected = reference(**data)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, actual, target in zip(expected._fields, result, expected, strict=True):
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        ratio = abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if actual.ndim == 3:
            assert actual[fixed].tobytes() == target[fixed].tobytes()
        else:
            silent = target == 0
            assert actual[silent].tobytes() == target[silent].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path):
    from neuron_sim.pbd.shape.pbd_volume_smoothing import kernel as smoothing

    launches = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2, instruction_counts

    def run(data, kernel=None):
        model, frame = smoothing.prepare(**data)
        if kernel is None:
            kernel = smoothing.build(model)
        assert kernel.sbuf_peak <= 212984
        parts = []
        for batch in kernel.batches(frame):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*batch)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                instruction_counts(folder)
            assert len(outputs) == 5 and all(value.shape[:2] == (128, 1) for value in outputs)
            parts.append(outputs)
        assert len(parts) == (frame.nenv + 127) // 128
        arrays = [np.concatenate(chunks)[:frame.nenv, 0] for chunks in zip(*parts, strict=True)]
        result = smoothing.VolumeSmoothingStep(*arrays[:3], *(array[:, :, 0] for array in arrays[3:]))
        _kernel_check(data, result)
        return result, kernel

    return run


@pytest.mark.parametrize('count,rounds', [(1, 0), (7, 4), (129, 2)])
def test_kernel_perturbed_shell(execute, count, rounds):
    data = _case(np.float32, count)
    rng = np.random.default_rng(62)
    data['iterations'] = rounds
    data['position'][:, 4] += [.25, -.125, .375]
    data['velocity'][:] = rng.uniform(-.12, .12, data['position'].shape)
    data['acceleration'][:] = rng.uniform(-.25, .25, data['position'].shape)
    data['inv_mass'][:] = rng.uniform(.5, 2, (count, 6))
    data['inv_mass'][:, 2] = 0
    data['compliance'][:, 0] = np.linspace(0, .5, count)
    data['rest_volume'][:, 0] = np.linspace(1.25, 1.5, count)
    result, _ = execute(data)
    if not rounds:
        np.testing.assert_array_equal(result.predicted_position, result.position)
        assert not result.correction.any()


def test_dynamic_shells(execute):
    data = _case(np.float32, 3)
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'face_valid'):
        data[name] = np.tile(data[name], (1, 2, 1) if data[name].ndim == 3 else (1, 2))
    data['position'][:, 6:] += [3, -1, 0]
    data['triangles'] = np.vstack((FACES, FACES[:, ::-1] + 6))
    data['face_component'] = np.repeat([0, 1], 8)
    data['rest_volume'] = np.array([[1, -1.5], [1.5, np.nan], [1.2, -1]], np.float32)
    data['compliance'] = np.array([[0, .25], [.5, np.nan], [.125, .5]], np.float32)
    data['face_valid'][1, 8:] = False
    before, kernel = execute(data)
    assert before.correction[0, 0] > 0 > before.correction[0, 1]
    data['position'][:, 4] += [.125, .25, .375]
    data['inv_mass'][0, 1] = 0
    data['rest_volume'][:, 0] += .25
    data['face_valid'][1, 0] = False
    data['valid'][2, 3] = False
    after, _ = execute(data, kernel)
    assert not np.array_equal(before.position[:, :6], after.position[:, :6])
    for first, second in zip(before, after, strict=True):
        start = 6 if first.ndim == 3 else 1
        np.testing.assert_array_equal(first[:, start:], second[:, start:])


def test_degenerate_duplicate_and_open(execute):
    data = _case(np.float32, 7)
    data['triangles'] = np.vstack((FACES, FACES[0], [0, 2, 6]))
    data['face_component'] = np.zeros(10, int)
    data['face_valid'] = np.ones((7, 10), bool)
    data['face_valid'][:6, 8] = False
    data['face_valid'][2, 0] = False
    for name in ('position', 'velocity', 'acceleration'):
        data[name] = np.pad(data[name], ((0, 0), (0, 1), (0, 0)))
    data['valid'] = np.ones((7, 7), bool)
    data['inv_mass'] = np.ones((7, 7), np.float32)
    data['valid'][1, 6] = False
    data['position'][1, 6] = data['inv_mass'][1, 6] = np.nan
    data['position'][3, 6, 1] = .125
    data['position'][4, 4] = data['position'][4, 1]
    data['face_valid'][5, 8] = True
    data['face_valid'][5, 0] = False
    result, _ = execute(data)
    np.testing.assert_array_equal(result.volume[:, 0] > 0, [True, True, False, False, False, True, False])


def test_fixed_and_single_tip(execute):
    data = _case(np.float32, 4)
    data['position'][:, 4] = [.375, -0., 1.5]
    data['inv_mass'].fill(0)
    data['inv_mass'][1:, 4] = 2
    data['compliance'][:, 0] = [0, 0, .125, 1]
    result, _ = execute(data)
    assert result.correction[0, 0] == 0 and result.volume[0, 0] != data['rest_volume'][0, 0]
    np.testing.assert_array_equal(result.position[0], data['position'][0])


def test_unequal_degrees(execute):
    data = _case(np.float32)
    data['triangles'] = np.array([[0, 1, 4], [1, 2, 4], [2, 0, 4], [1, 0, 5], [2, 1, 5], [0, 2, 5]])
    data['face_component'] = np.zeros(6, int)
    data['face_valid'] = np.ones((1, 6), bool)
    data['position'][0, :3] = [[1, -1, 0], [0, 1, 0], [-1, -1, 0]]
    data['position'][0, 4] = [.25, 0, 1.5]
    data['iterations'] = 3
    data['compliance'].fill(.125)
    data['rest_volume'].fill(5/3)
    result, _ = execute(data)
    np.testing.assert_array_equal(result.position[:, 3], data['position'][:, 3])


def test_empty_shell(execute):
    data = _case(np.float32)
    data['triangles'] = FACES[:0]
    data['face_component'] = np.empty(0, int)
    data['face_valid'] = np.empty((1, 0), bool)
    data['rest_volume'].fill(np.nan)
    data['compliance'].fill(np.nan)
    data['acceleration'][:, 1] = [.25, -.5, 1]
    result, _ = execute(data)
    assert result.position.tobytes() == result.predicted_position.tobytes()
    assert not result.volume.any() and not result.correction.any()
