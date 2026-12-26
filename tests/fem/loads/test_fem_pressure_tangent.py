"""Two-level checks of the independent follower-pressure binding."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.loads.fem_pressure_tangent.reference import fem_pressure_tangent
from neuron_sim.fem.loads.fem_pressure_tangent.reference import fem_pressure_tangent as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


FACE = np.array([[0, 1, 2]])
REFERENCE_TRIANGLE = [[[0, 0, 0], [2, 0, 0], [0, 3, 0]]]


@pytest.mark.parametrize('motion, change', [
    ('translation', [0, 0, 0]),
    ('rotation', [0, -3, 0]),
    ('stretch', [0, 0, 6]),
    ('tilt', [-3, 0, 0]),
])
def test_motion(dtype, motion, change):
    position = np.array(REFERENCE_TRIANGLE, dtype=dtype)
    direction = {
        'translation': np.full_like(position, 4),
        'rotation': np.cross(np.array([1, 0, 0], dtype=dtype), position),
        'stretch': position,
        'tilt': np.array([[[0, 0, 0], [0, 0, 2], [0, 0, 0]]], dtype=dtype),
    }[motion]
    result = fem_pressure_tangent(FACE, position, direction, 6)
    np.testing.assert_array_equal(result.area_vector, [[[0, 0, 3]]])
    np.testing.assert_array_equal(result.delta_area_vector, [[change]])
    np.testing.assert_array_equal(result.external_force, [[[0, 0, -6]] * 3])
    np.testing.assert_array_equal(result.action, np.broadcast_to(-2 * np.array(change), position.shape))


@pytest.mark.parametrize('pressure', [0, -2, 5])
def test_reference_pressure_only(dtype, pressure):
    position = np.array(REFERENCE_TRIANGLE, dtype=dtype)
    result = fem_pressure_tangent(FACE, position, np.zeros_like(position), pressure, -4)
    np.testing.assert_array_equal(result.delta_area_vector, 0)
    np.testing.assert_array_equal(result.external_force, [[[0, 0, -pressure]] * 3])
    np.testing.assert_array_equal(result.action, [[[0, 0, 4]] * 3])


@pytest.mark.parametrize('flip', ['winding', 'geometry'])
def test_flip(dtype, flip):
    position = np.array(REFERENCE_TRIANGLE, dtype=dtype)
    faces = FACE[:, ::-1] if flip == 'winding' else FACE
    if flip == 'geometry':
        position[..., 1] *= -1
    result = fem_pressure_tangent(faces, position, position, 2, 1)
    np.testing.assert_array_equal(result.area_vector, [[[0, 0, -3]]])
    np.testing.assert_array_equal(result.delta_area_vector, [[[0, 0, -6]]])
    np.testing.assert_array_equal(result.external_force, [[[0, 0, 2]] * 3])
    np.testing.assert_array_equal(result.action, [[[0, 0, 5]] * 3])


def test_collapse(dtype):
    position = np.zeros((2, 3, 3), dtype=dtype)
    position[0, :, 0] = [0, 2, 4]
    direction = np.zeros_like(position)
    direction[:, 2, 1] = 3
    result = fem_pressure_tangent(FACE, position, direction, 2, 7)
    np.testing.assert_array_equal(result.area_vector, 0)
    np.testing.assert_array_equal(result.external_force, 0)
    np.testing.assert_array_equal(result.delta_area_vector, [[[0, 0, 3]], [[0, 0, 0]]])
    np.testing.assert_array_equal(result.action[0], [[0, 0, -2]] * 3)
    np.testing.assert_array_equal(result.action[1], 0)


def _reference(faces, position, direction, pressure, increment):
    vertices = position[:, faces]
    following = np.roll(vertices, -1, axis=2)
    area = np.cross(vertices, following).sum(axis=2) / 2
    opposite = following - np.roll(vertices, 1, axis=2)
    terms = np.cross(direction[:, faces], opposite) / 2
    change = terms.sum(axis=2)
    incidence = np.eye(position.shape[1])[faces].sum(axis=1).T / 3
    load = -pressure * area
    geometric = -pressure * change
    applied = -increment * area
    values = area, change, incidence @ load, incidence @ (geometric + applied)
    scales = abs(area), abs(terms).sum(axis=2), incidence @ abs(load), incidence @ (abs(geometric) + abs(applied))
    return values, scales


def _central(faces, position, direction, pressure, increment):
    def loads(step):
        current = position + step * direction
        force = np.zeros_like(current)
        areas = []
        for index, nodes in enumerate(faces):
            first, second, third = current[:, nodes].transpose(1, 0, 2)
            area = np.cross(first, second) + np.cross(second, third) + np.cross(third, first)
            areas.append(area / 2)
            force[:, nodes] -= (pressure[:, index] + step * increment[:, index])[:, None] * area[:, None] / 6
        return np.stack(areas, axis=1), force

    def slope(step):
        return [(plus - minus) / (2 * step) for plus, minus in zip(loads(step), loads(-step), strict=True)]

    return [(4 * fine - coarse) / 3 for fine, coarse in zip(slope(0.125), slope(0.25), strict=True)]


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_shared_nodes(dtype, nenv):
    rng = np.random.default_rng(53053)
    faces = np.array([[2, 0, 4], [4, 0, 1], [1, 0, 3], [3, 0, 2]])
    position, direction = rng.uniform(-1, 1, (2, nenv, 6, 3)).astype(dtype)
    pressure = rng.uniform(-3, 3, (nenv, len(faces))).astype(dtype)
    increment = rng.uniform(-2, 2, (nenv, 1)).astype(dtype)
    result = fem_pressure_tangent(faces, position, direction, pressure, increment)
    inputs = (faces, position.astype(float), direction.astype(float), pressure[..., None].astype(float),
              np.broadcast_to(increment, pressure.shape)[..., None].astype(float))
    expected, scales = _reference(*inputs)
    if dtype == np.float64:
        delta_area, action = _central(*inputs)
        np.testing.assert_allclose(result.delta_area_vector, delta_area, atol=128*np.finfo(dtype).eps, rtol=0)
        np.testing.assert_allclose(result.action, action, atol=128*np.finfo(dtype).eps, rtol=0)
    for actual, target, scale in zip(result, expected, scales, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert ratio.max() <= 1
    np.testing.assert_array_equal(result.external_force[:, 5], 0)
    np.testing.assert_array_equal(result.action[:, 5], 0)


def test_empty(dtype):
    position = np.array(REFERENCE_TRIANGLE, dtype=dtype)
    result = fem_pressure_tangent(FACE[:0], position, position, 3, 1)
    assert result.area_vector.shape == result.delta_area_vector.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.external_force, np.zeros_like(position))
    np.testing.assert_array_equal(result.action, np.zeros_like(position))


@pytest.mark.parametrize('faces, error', [
    (FACE.astype(float), ValueError), (FACE[:, :2], ValueError), (FACE - 1, IndexError), (FACE + 1, IndexError),
])
def test_invalid_faces(faces, error):
    position = np.array(REFERENCE_TRIANGLE, dtype=float)
    with pytest.raises(error):
        fem_pressure_tangent(faces, position, position, 1)


FAN = np.array([[2, 0, 4], [0, 1, 4], [1, 3, 0], [3, 0, 2]])
KERNEL_TRIANGLE = np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0]]], np.float32)


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.fem.loads.fem_pressure_tangent import kernel as fem

    if request.param == 'nki':
        return fem.PressureKernel.run
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.namespace()

    def compiled(kernel, position, direction, pressure, delta_pressure):
        shape = (len(position), kernel.shapes[2][2])
        data = SimpleNamespace(nenv=len(position), position=position, direction=direction,
                               pressure=np.broadcast_to(pressure, shape),
                               delta_pressure=np.broadcast_to(delta_pressure, shape))
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(len(batches))
            folder.mkdir()
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            for output, rows in zip(outputs, (shape[1], shape[1], position.shape[1], position.shape[1]), strict=True):
                assert output.shape == (128, kernel.G, rows, 3)
            batches.append(outputs)
        return fem.FemPressureTangent(*(np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:len(position)]
                                       for parts in zip(*batches, strict=True)))

    return compiled


def _check(launch, faces, position, direction, pressure, increment=0):
    from neuron_sim.fem.loads.fem_pressure_tangent import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    kernel = fem.build(faces, position.shape[1])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    actual = launch(kernel, position, direction, pressure, increment)
    expected = numpy_ref(faces, position, direction, pressure, increment)
    assert kernel.writes == expected._fields
    shape = expected.area_vector.shape[:2]
    pressure = np.broadcast_to(np.asarray(pressure, np.float32), shape)[..., None]
    increment = np.broadcast_to(np.asarray(increment, np.float32), shape)[..., None]
    load = abs(pressure * expected.area_vector)
    tangent = abs(pressure * expected.delta_area_vector) + abs(increment * expected.area_vector)
    incidence = np.eye(position.shape[1])[faces].sum(axis=1).T / 3
    base, head, tail = faces.T
    first = np.cross(direction[:, head] - direction[:, base], position[:, tail] - position[:, base])
    second = np.cross(position[:, head] - position[:, base], direction[:, tail] - direction[:, base])
    scales = (abs(expected.area_vector), (abs(first) + abs(second)) / 2, incidence @ load, incidence @ tangent)
    for name, value, ref, scale in zip(kernel.writes, actual, expected, scales, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        error = abs(value.astype(float) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale.astype(float)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, ratio.max())
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
def test_rotation(launch):
    direction = np.cross(np.array([1, 0, 0], np.float32), KERNEL_TRIANGLE)
    result = _check(launch, FACE, KERNEL_TRIANGLE, direction, 6)
    np.testing.assert_array_equal(result.delta_area_vector, [[[0, -3, 0]]])
    np.testing.assert_array_equal(result.action, [[[0, 6, 0]] * 3])


@pytest.mark.simulator
@pytest.mark.compiled
def test_scale_reversed_winding(launch):
    result = _check(launch, FACE[:, ::-1], KERNEL_TRIANGLE, KERNEL_TRIANGLE, 2, 1)
    np.testing.assert_array_equal(result.area_vector, [[[0, 0, -3]]])
    np.testing.assert_array_equal(result.delta_area_vector, [[[0, 0, -6]]])
    np.testing.assert_array_equal(result.action, [[[0, 0, 5]] * 3])


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_pressure_only(launch):
    position = np.repeat(KERNEL_TRIANGLE, 7, axis=0)
    pressure = np.arange(-3, 4, dtype=np.float32)[:, None]
    increment = 4 - pressure
    result = _check(launch, FACE, position, np.zeros_like(position), pressure, increment)
    np.testing.assert_array_equal(result.delta_area_vector, 0)
    np.testing.assert_array_equal(result.action[:, :, 2], np.repeat(-increment, 3, axis=1))


@pytest.mark.simulator
@pytest.mark.compiled
def test_degenerate_opening(launch):
    position = np.zeros((2, 3, 3), np.float32)
    position[0, :, 0] = [0, 2, 4]
    direction = np.zeros_like(position)
    direction[:, 2, 1] = 3
    result = _check(launch, FACE, position, direction, 2, 7)
    np.testing.assert_array_equal(result.external_force, 0)
    np.testing.assert_array_equal(result.action[0], [[0, 0, -2]] * 3)
    np.testing.assert_array_equal(result.action[1], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_shared_nodes(launch, nenv):
    rng = np.random.default_rng(153053)
    position, direction = rng.normal(size=(2, nenv, 6, 3)).astype(np.float32)
    pressure = rng.uniform(-3, 3, (nenv, len(FAN))).astype(np.float32)
    increment = rng.uniform(-2, 2, (nenv, 1)).astype(np.float32)
    result = _check(launch, FAN, position, direction, pressure, increment)
    np.testing.assert_array_equal(result.external_force[:, 5], 0)
    np.testing.assert_array_equal(result.action[:, 5], 0)


@pytest.mark.simulator
def test_reuse_and_padding():
    from neuron_sim.fem.loads.fem_pressure_tangent import kernel as fem

    kernel = fem.build(FAN, 6, G=2)
    rng = np.random.default_rng(153)
    position, direction = rng.normal(size=(2, 257, 6, 3)).astype(np.float32)
    pressure = np.array([1, 2, 3, 4], np.float32)
    before = kernel.run(position, direction, pressure)
    increment = np.zeros((257, 4), np.float32)
    increment[-1, 1] = 3
    after = kernel.run(position, direction, pressure, increment)
    for old, new in zip(before[:3], after[:3], strict=True):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(before.action[:-1], after.action[:-1])
    np.testing.assert_array_equal(np.flatnonzero((before.action[-1] != after.action[-1]).any(axis=1)), [0, 1, 4])


@pytest.mark.simulator
def test_empty_faces():
    from neuron_sim.fem.loads.fem_pressure_tangent import kernel as fem

    result = fem.fem_pressure_tangent(FACE[:0], KERNEL_TRIANGLE, KERNEL_TRIANGLE, 1)
    assert result.area_vector.shape == result.delta_area_vector.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.external_force, 0)
    np.testing.assert_array_equal(result.action, 0)
