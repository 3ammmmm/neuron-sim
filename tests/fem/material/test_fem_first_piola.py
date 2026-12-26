"""Component and spatial rotation checks for first Piola stress.
"""

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import rotate
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _components(gradient, stress, valid):
    expected = np.zeros(gradient.shape, dtype=np.float64)
    for env, elem in np.argwhere(np.broadcast_to(valid, gradient.shape[:2])):
        mapping = gradient[env, elem].astype(np.float64)
        material = stress[env, elem].astype(np.float64)
        for row, col in np.ndindex(3, 3):
            expected[env, elem, row, col] = (
                mapping[row, 0] * material[0, col]
                + mapping[row, 1] * material[1, col]
                + mapping[row, 2] * material[2, col]
            )
    return expected


def _check(gradient, stress, valid):
    result = fem_first_piola(gradient, stress, valid)
    assert result.shape == gradient.shape and result.dtype == gradient.dtype
    np.testing.assert_array_equal(result[~np.broadcast_to(valid, result.shape[:2])], 0)
    tolerance = 32 * np.finfo(gradient.dtype).eps
    np.testing.assert_allclose(result, _components(gradient, stress, valid), atol=tolerance, rtol=tolerance)
    return result


_STRESS = [[2, -1, 3], [-1, 4, 1], [3, 1, -2]]


@pytest.mark.parametrize('mapping, expected', [
    (np.eye(3), _STRESS),
    ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[1, -4, -1], [2, -1, 3], [3, 1, -2]]),
    (np.diag([2, 0.5, 3]), [[4, -2, 6], [-0.5, 2, 0.5], [9, 3, -6]]),
    ([[1, 2, 0], [0, 1, 0], [0, 0, 1]], [[0, 7, 5], [-1, 4, 1], [3, 1, -2]]),
    (np.diag([1, 0, -1]), [[2, -1, 3], [0, 0, 0], [-3, -1, 2]]),
], ids=['identity', 'rotation', 'stretch', 'shear', 'singular'])
def test_analytic(dtype, mapping, expected):
    gradient = np.array([[mapping]], dtype=dtype)
    stress = np.array([[_STRESS]], dtype=dtype)
    result = _check(gradient, stress, np.array([True]))
    np.testing.assert_array_equal(result[0, 0], expected)


def test_no_response(dtype):
    gradient = np.array([[np.diag([2, 1, 3]), np.eye(3), np.zeros((3, 3))]], dtype=dtype)
    stress = np.array([[np.zeros((3, 3)), _STRESS, _STRESS]], dtype=dtype)
    gradient[0, 1] = np.inf
    stress[0, 2] = np.inf
    with np.errstate(all='raise'):
        result = _check(gradient, stress, np.array([True, False, False]))
    np.testing.assert_array_equal(result, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_isolation(dtype, nenv):
    rng = np.random.default_rng(4004)
    gradient = rng.uniform(-1, 1, (nenv, 4, 3, 3)).astype(dtype)
    samples = rng.uniform(-1, 1, gradient.shape).astype(dtype)
    stress = (samples + samples.swapaxes(-1, -2)) / 2
    valid = np.indices((nenv, 4)).sum(axis=0) % 4 != 2
    gradient[~valid] = np.nan
    stress[~valid] = np.nan
    gradient.setflags(write=False)
    stress.setflags(write=False)
    _check(gradient, stress, valid)


def test_rotated_current_nodes(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 1, -1]], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    current = np.array([[[0, 0, 0], [1, 0.3, 0], [-0.2, 1.5, 0.4], [0.1, 0, 1.2], [1, 1, -1]]], dtype=dtype)
    stress = np.array([[_STRESS, np.diag([1, -2, 0.5])]], dtype=dtype)
    base, volume, _ = tet_gradients(reference, tets, current)
    valid = volume > 0
    expected = _components(base, stress, valid)

    samples = np.random.default_rng(604).standard_normal((129, 4), dtype=dtype)
    quats = samples / np.linalg.norm(samples, axis=-1, keepdims=True)
    rotated = rotate(current, quats[:, None, :])
    gradient, _, _ = tet_gradients(reference, tets, rotated)
    result = _check(gradient, np.broadcast_to(stress, gradient.shape), valid)
    columns = rotate(expected.swapaxes(-1, -2), quats[:, None, None, :])
    tolerance = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(result, columns.swapaxes(-1, -2), atol=tolerance, rtol=tolerance)
