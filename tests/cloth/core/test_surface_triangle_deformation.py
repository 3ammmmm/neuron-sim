"""Closed-form checks for ordered surface deformation, then the kernel against the reference.

Kernel part: independent edge, area and orientation checks for the NKI triangle map.
"""

from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation as numpy_ref

BASIS = np.array([[2, 2], [-1, 2], [2, -1]]) / 3
COORDS = np.array([[3, 3], [0, 6]])
REFERENCE = np.array([[1, -2, 3], [3, -3, 5], [7, 1, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, dtype):
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=32 * eps, rtol=32 * eps)


@pytest.mark.parametrize('mapping, shift', [
    (np.eye(3), 0),
    (np.eye(3), [7, -3, 9]),
    (2.5 * np.eye(3), 0),
    (np.diag([0.5, 2, 3]), 0),
    ([[1, 2, 0], [0, 1, -1], [0, 0, 1]], [2, -1, 3]),
    ([[-1, 2, 1], [3, 0, -1], [0, 1, 2]], 0),
], ids=['identity', 'translation', 'uniform', 'anisotropic', 'shear', 'oblique'])
def test_reference_affine(dtype, mapping, shift):
    current = REFERENCE @ np.transpose(mapping) + shift
    result = surface_triangle_deformation(REFERENCE.astype(dtype), current.astype(dtype))
    assert result.gradient.shape == (3, 2)
    assert result.valid.shape == result.reference_area.shape == result.current_area.shape == ()
    assert result.valid.dtype == np.bool_ and result.valid
    assert result.gradient.dtype == result.reference_area.dtype == result.current_area.dtype == dtype
    _close(result.gradient, mapping @ BASIS, dtype)
    _close(result.gradient @ COORDS, (current[1:] - current[0]).T, dtype)
    _close(result.reference_area, 9, dtype)
    stretches = np.linalg.svd(mapping @ BASIS, compute_uv=False)
    _close(result.current_area / result.reference_area, stretches.prod(), dtype)


def test_uniform_quaternion_rotations(dtype):
    samples = np.random.default_rng(603).normal(size=(129, 4))
    quats = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    scalar, vector = quats[:, :1, None], quats[:, None, 1:]
    basis = np.broadcast_to(BASIS.T, (129, 2, 3))
    rotated = basis + 2 * np.cross(vector, np.cross(vector, basis) + scalar * basis)
    current = np.zeros((129, 3, 3), dtype=dtype)
    current[:, 1:] = COORDS.T @ rotated
    result = surface_triangle_deformation(REFERENCE.astype(dtype), current)
    assert result.valid.all()
    _close(result.gradient, rotated.swapaxes(-2, -1), dtype)
    metric = result.gradient.swapaxes(-2, -1) @ result.gradient
    _close(metric, np.broadcast_to(np.eye(2), metric.shape), dtype)
    _close(result.current_area, 9, dtype)


@pytest.mark.parametrize('order', list(permutations(range(3))))
def test_reference_ordered_frame(dtype, order):
    reference = REFERENCE[list(order)]
    edges = reference[1:] - reference[0]
    first = edges[0] / np.linalg.norm(edges[0])
    normal = np.cross(*edges) / 18
    frame = np.column_stack((first, np.cross(normal, first)))
    current = reference[:, [2, 0, 1]]
    result = surface_triangle_deformation(reference.astype(dtype), current.astype(dtype))
    _close(result.gradient, frame[[2, 0, 1]], dtype)
    _close(result.gradient @ (frame.T @ edges.T), (current[1:] - current[0]).T, dtype)
    _close(result.current_area, 9, dtype)


@pytest.mark.parametrize('line', [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 3, -2]])
def test_singular_reference_vs_collapsed_current(dtype, line):
    collapsed = np.outer(line, [1, -2, 3]).astype(dtype)
    reference = REFERENCE.astype(dtype)
    with np.errstate(all='raise'):
        invalid = surface_triangle_deformation(collapsed, reference)
        valid = surface_triangle_deformation(reference, collapsed)
    assert not invalid.valid and valid.valid
    assert invalid.reference_area == valid.current_area == 0
    _close(invalid.current_area, 9, dtype)
    _close(valid.reference_area, 9, dtype)
    np.testing.assert_array_equal(invalid.gradient, np.zeros((3, 2)))
    _close(valid.gradient @ COORDS, (collapsed[1:] - collapsed[0]).T, dtype)


def test_independent_faces_and_environments(dtype):
    reference = np.stack([REFERENCE, 2 * REFERENCE, REFERENCE * 0]).astype(dtype)
    reference.flags.writeable = False
    scales = np.arange(1, 8, dtype=dtype)
    current = scales[:, None, None, None] * np.broadcast_to(REFERENCE.astype(dtype), reference.shape)
    result = surface_triangle_deformation(reference, current)
    assert result.gradient.shape == (7, 3, 3, 2)
    np.testing.assert_array_equal(result.valid, np.tile([True, True, False], (7, 1)))
    _close(result.reference_area, np.tile([9, 36, 0], (7, 1)), dtype)
    _close(result.current_area, np.outer(scales**2, [9, 9, 9]), dtype)
    _close(result.gradient, np.outer(scales, [1, 0.5, 0])[..., None, None] * BASIS, dtype)
    current[3, 1] = 0
    changed = surface_triangle_deformation(reference, current)
    assert changed.valid[3, 1] and changed.current_area[3, 1] == 0
    untouched = np.ones((7, 3), dtype=bool)
    untouched[3, 1] = False
    for before, after in zip(result, changed, strict=True):
        np.testing.assert_array_equal(before[untouched], after[untouched])


REF = REFERENCE.astype(np.float32)


def _check(result, reference, current):
    expected = numpy_ref(reference, current)
    for actual, want in zip(result, expected, strict=True):
        assert actual.shape == want.shape and actual.dtype == want.dtype
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(actual, want)
        else:
            assert np.isfinite(actual).all()
            _close(actual, want, np.float32)
    for vertices, area in ((reference, result.reference_area), (current, result.current_area)):
        edges = vertices[..., 1:, :].astype(np.float64) - vertices[..., :1, :]
        magnitude = np.linalg.norm(np.cross(edges[..., 0, :], edges[..., 1, :]), axis=-1)
        _close(area, np.broadcast_to(magnitude / 2, area.shape), np.float32)


def _run(reference, current, **options):
    from neuron_sim.cloth.core.surface_triangle_deformation import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        result = kernel.surface_triangle_deformation(reference, current, **options)
    _check(result, reference, current)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('mapping, shift', [
    (np.eye(3), 0),
    (np.eye(3), [7, -3, 9]),
    (2.5 * np.eye(3), 0),
    (np.diag([0.5, 2, 3]), 0),
    ([[1, 2, 0], [0, 1, -1], [0, 0, 1]], [2, -1, 3]),
    ([[-1, 2, 1], [3, 0, -1], [0, 1, 2]], 0),
], ids=['identity', 'translation', 'uniform', 'anisotropic', 'shear', 'oblique'])
def test_kernel_affine(mapping, shift):
    current = (REFERENCE @ np.transpose(mapping) + shift).astype(np.float32)
    result = _run(REF, current)
    assert result.valid
    _close(result.gradient, mapping @ BASIS, np.float32)
    _close(result.gradient @ COORDS, (current[1:] - current[0]).T, np.float32)
    stretches = np.linalg.svd(mapping @ BASIS, compute_uv=False)
    _close(result.current_area / result.reference_area, stretches.prod(), np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('order', list(permutations(range(3))))
def test_kernel_ordered_frame(order):
    reference = REF[list(order)]
    current = reference[:, [2, 0, 1]]
    result = _run(reference, current)
    edges = reference[1:].astype(np.float64) - reference[0]
    first = edges[0] / np.linalg.norm(edges[0])
    frame = np.column_stack((first, np.cross(np.cross(*edges) / 18, first)))
    _close(result.gradient, frame[[2, 0, 1]], np.float32)
    _close(result.gradient @ (frame.T @ edges.T), (current[1:] - current[0]).T, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('line', [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 3, -2]])
def test_collapse(line):
    collapsed = np.outer(line, [1, -2, 3]).astype(np.float32)
    with np.errstate(all='raise'):
        result = _run(np.stack([collapsed, REF]), np.stack([REF, collapsed]))
    np.testing.assert_array_equal(result.valid, [False, True])
    np.testing.assert_array_equal(result.gradient[0], 0)
    _close(result.gradient[1] @ COORDS, (collapsed[1:] - collapsed[0]).T, np.float32)


@pytest.mark.simulator
def test_strict_sine_threshold():
    reference = np.zeros((3, 3, 3), np.float32)
    reference[:, 1:, 0] = 1
    reference[:, 2, 1] = np.array([0.5, 1, 2]) * np.finfo(np.float32).eps
    result = _run(reference, reference)
    np.testing.assert_array_equal(result.valid, [False, False, True])
    assert (result.reference_area > 0).all()
    np.testing.assert_array_equal(result.gradient[:2], 0)


@pytest.mark.simulator
def test_scale_independent_validity():
    scales = np.array([2.**-40, 1., 2.**34], np.float32)
    reference = scales[:, None, None] * REF
    result = _run(reference, reference)
    assert result.valid.all()
    _close(result.gradient, np.broadcast_to(BASIS, result.gradient.shape), np.float32)
    _close(result.reference_area / scales**2, 9, np.float32)


def _rotations(nenv):
    samples = np.random.default_rng(603).normal(size=(nenv, 4))
    quats = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    scalar, vector = quats[:, :1, None], quats[:, None, 1:]
    rotated = BASIS.T + 2 * np.cross(vector, np.cross(vector, BASIS.T) + scalar * BASIS.T)
    current = np.zeros((nenv, 3, 3), np.float32)
    current[:, 1:] = COORDS.T @ rotated
    return current, rotated.swapaxes(-2, -1)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotations(nenv):
    current, rotated = _rotations(nenv)
    result = _run(REF, current)
    _close(result.gradient, rotated, np.float32)
    _close(result.gradient @ COORDS, current[:, 1:].transpose(0, 2, 1), np.float32)
    metric = result.gradient.swapaxes(-2, -1) @ result.gradient
    _close(metric, np.broadcast_to(np.eye(2), metric.shape), np.float32)


@pytest.mark.simulator
def test_shared_faces():
    reference = np.stack([REF, 2 * REF, REF * 0])
    reference.flags.writeable = False
    scales = np.arange(1, 8, dtype=np.float32)
    current = scales[:, None, None, None] * np.broadcast_to(REF, reference.shape)
    result = _run(reference, current, G=2)
    _close(result.gradient, np.outer(scales, [1, 0.5, 0])[..., None, None] * BASIS, np.float32)
    current[3, 1] = 0
    changed = _run(reference, current, G=2)
    untouched = np.ones((7, 3), bool)
    untouched[3, 1] = False
    for before, after in zip(result, changed, strict=True):
        np.testing.assert_array_equal(before[untouched], after[untouched])


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.cloth.core.surface_triangle_deformation import kernel
    from tests.support import compiled

    current, _ = _rotations(128)
    reference = np.broadcast_to(REF, current.shape).copy()
    reference[0] = 0
    reference[1, 2] = 2 * REF[1] - REF[0]
    current[2] = np.outer([1, 3, -2], [1, -2, 3])
    reference[3:5] = np.array([2.**-40, 2.**34], np.float32)[:, None, None] * REF
    reference[5:8] = 0
    reference[5:8, 1:, 0] = 1
    reference[5:8, 2, 1] = np.array([0.5, 1, 2]) * np.finfo(np.float32).eps
    current[3:8] = reference[3:8]
    _run(reference, current)
    program = kernel.build()
    compile_trn2 = compiled.compile_trn2
    args = reference.reshape(program.shapes[0]), current.reshape(program.shapes[1])
    neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    gradient, ref_area, area, valid = outputs
    np.testing.assert_array_equal(valid.ravel(), numpy_ref(reference, current).valid)
    result = kernel.TriangleDeformation(gradient.reshape(128, 3, 2), ref_area.ravel(), area.ravel(),
                                        valid.ravel().astype(bool))
    _check(result, reference, current)
