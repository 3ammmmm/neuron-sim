"""Check surface strain against analytic maps and independent edge lengths.
"""

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import rotate
from neuron_sim.cloth.core.surface_green_strain import surface_green_strain
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation

REFERENCE = np.array([[0, 0, 0], [2, 0, 0], [1, 2, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _from_lengths(current):
    """Invert Δlength² = 2 sᵀ E s for edges (2,0), (1,2), (-1,2)."""
    origin, first, second = np.moveaxis(current, -2, 0)
    change01 = np.sum((first - origin)**2, axis=-1) - 4
    change02 = np.sum((second - origin)**2, axis=-1) - 5
    change12 = np.sum((second - first)**2, axis=-1) - 5
    strain = np.empty((*current.shape[:-2], 2, 2), dtype=current.dtype)
    strain[..., 0, 0] = change01 / 8
    strain[..., 1, 1] = (change02 + change12 - change01 / 2) / 16
    strain[..., 0, 1] = strain[..., 1, 0] = (change02 - change12) / 16
    return strain


@pytest.mark.parametrize('columns, expected', [
    ([[1, 0, 0], [0, 1, 0]], np.zeros((2, 2))),
    ([[0, 0, 1], [-1, 0, 0]], np.zeros((2, 2))),
    ([[0.5, 0, 0], [0, 2, 0]], np.diag([-0.375, 1.5])),
    ([[1, 0, 0], [-0.5, 1, 0]], [[0, -0.25], [-0.25, 0.125]]),
    ([[1, 0.5, 0], [0.5, 1, 0]], [[0.125, 0.5], [0.5, 0.125]]),
    ([[0, 0, 1], [0, 0, 2]], [[0, 1], [1, 1.5]]),
    ([[0, 0, 0], [0, 0, 0]], np.diag([-0.5, -0.5])),
], ids=['identity', 'rotation', 'anisotropic', 'simple_shear', 'pure_shear', 'line', 'point'])
def test_analytic(dtype, columns, expected):
    reference = REFERENCE.astype(dtype)
    current = reference[:, :2] @ np.array(columns, dtype=dtype)
    face = surface_triangle_deformation(reference, current)
    assert face.valid
    strain = surface_green_strain(face.gradient, face.valid)
    assert strain.shape == (2, 2) and strain.dtype == dtype
    np.testing.assert_array_equal(strain, expected)
    np.testing.assert_array_equal(strain, _from_lengths(current))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_faces(dtype, nenv):
    samples = np.random.default_rng(607).standard_normal((nenv, 4), dtype=dtype)
    quats = samples / np.linalg.norm(samples, axis=-1, keepdims=True)
    reference = REFERENCE.astype(dtype)
    current = np.broadcast_to(reference, (nenv, 3, 3, 3)).copy()
    current[:, 1, 1, 0] += np.arange(1, nenv + 1, dtype=dtype) / 128
    current[:, 1, 2] = [0.5, 1.5, -1]
    current[:, 2, 1] = [-1, 0.5, 1]
    expected = _from_lengths(current)
    rotated = rotate(current, quats[:, None, None, :])
    tolerance = 32 * np.finfo(dtype).eps
    for rest in (reference, rotate(reference, quats[:, None, None, :])):
        faces = surface_triangle_deformation(rest, rotated)
        assert faces.valid.all()
        strain = surface_green_strain(faces.gradient, faces.valid)
        assert strain.shape == (nenv, 3, 2, 2) and strain.dtype == dtype
        np.testing.assert_array_equal(strain, strain.swapaxes(-2, -1))
        np.testing.assert_allclose(strain, expected, atol=tolerance, rtol=tolerance)


def test_invalid_between_valid_faces(dtype):
    reference = np.stack([REFERENCE, REFERENCE * 0, REFERENCE]).astype(dtype)
    current = np.broadcast_to(REFERENCE, (7, 3, 3, 3)).astype(dtype)
    current[:, 0, 2, 0] = 2
    current[:, 2] = 0
    faces = surface_triangle_deformation(reference, current)
    np.testing.assert_array_equal(faces.valid, np.tile([True, False, True], (7, 1)))
    expected = np.zeros((7, 3, 2, 2), dtype=dtype)
    expected[:, 0] = _from_lengths(current[:, 0])
    expected[:, 2] = np.diag([-0.5, -0.5])
    np.testing.assert_array_equal(surface_green_strain(faces.gradient, faces.valid), expected)
    faces.gradient[:, 1, 0] = np.inf
    faces.gradient.setflags(write=False)
    with np.errstate(all='raise'):
        np.testing.assert_array_equal(surface_green_strain(faces.gradient, faces.valid[0]), expected)


def test_environment_validity(dtype):
    reference = np.broadcast_to(REFERENCE, (129, 2, 3, 3)).astype(dtype)
    reference[-1, 0, 2] = [1, 0, 0]
    faces = surface_triangle_deformation(reference, np.zeros_like(reference))
    expected = np.tile(np.diag([-0.5, -0.5]), (129, 2, 1, 1))
    expected[-1, 0] = 0
    np.testing.assert_array_equal(surface_green_strain(faces.gradient, faces.valid), expected)
