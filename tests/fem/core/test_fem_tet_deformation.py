"""Closed-form and edge-based checks for linear tetrahedron kinematics."""

import mujoco
import numpy as np
import pytest

from neuron_sim.fem.core.fem_tet_deformation import run

pytestmark = pytest.mark.parametrize("dtype", [np.float64, np.float32])
NODES = np.array([[1, 2, -1], [3, 3, 0], [0, 4, 0], [2, 1, 2], [0, 2, -4], [4, 5, 2]])
TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [1, 2, 3, 5]], dtype=np.int32)
ROTATION = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
STRETCH = np.diag([1.5, 0.5, 2])


def _close(actual, expected, dtype):
    assert actual.dtype == dtype
    assert np.isfinite(actual).all()
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=16 * eps, rtol=16 * eps)


def _triple(edges):
    first, second, third = np.moveaxis(edges, -2, 0)
    return (
        first[..., 0] * (second[..., 1] * third[..., 2] - second[..., 2] * third[..., 1])
        + first[..., 1] * (second[..., 2] * third[..., 0] - second[..., 0] * third[..., 2])
        + first[..., 2] * (second[..., 0] * third[..., 1] - second[..., 1] * third[..., 0])
    )


def _check(reference, tets, current):
    gradient, volume, ratio = run(reference, tets, current)
    dtype = reference.dtype
    assert gradient.shape == (len(current), len(tets), 3, 3)
    assert volume.shape == (len(tets),)
    assert ratio.shape == (len(current), len(tets))
    for index, tet in enumerate(tets):
        rest = reference[tet].astype(np.float64)
        moved = current[:, tet].astype(np.float64)
        rest_edges = rest[1:] - rest[0]
        moved_edges = moved[:, 1:] - moved[:, :1]
        expected = np.linalg.solve(rest_edges, moved_edges).swapaxes(-1, -2)
        _close(gradient[:, index], expected, dtype)
        recovered = gradient[:, index] @ rest_edges.T.astype(dtype)
        _close(recovered, moved_edges.swapaxes(-1, -2), dtype)
        signed = _triple(rest_edges)
        _close(volume[index], abs(signed) / 6, dtype)
        _close(ratio[:, index], _triple(moved_edges) / signed, dtype)
    return gradient, volume, ratio


@pytest.mark.parametrize(
    "matrix, offset",
    [
        pytest.param(np.eye(3), 0, id="identity"),
        pytest.param(np.eye(3), [5, -3, 0.25], id="translation"),
        pytest.param(ROTATION, 0, id="rotation"),
        pytest.param(1.5 * np.eye(3), 0, id="isotropic"),
        pytest.param(STRETCH, 0, id="stretch"),
        pytest.param(np.array([[1, 0, 0.75], [0, 1, 0], [0, 0, 1]]), 0, id="shear"),
        pytest.param(ROTATION @ STRETCH, [1, -2, 3], id="rotated-stretch"),
        pytest.param(np.diag([1, 1, 0]), 0, id="flat"),
        pytest.param(np.diag([-1, 1, 2]), 0, id="inverted"),
    ],
)
def test_affine(dtype, matrix, offset):
    reference = NODES.astype(dtype)
    current = (reference @ matrix.T + offset).astype(dtype)[None]
    gradient, _, ratio = _check(reference, TETS, current)
    _close(gradient, np.broadcast_to(matrix, gradient.shape), dtype)
    np.testing.assert_array_equal(ratio, np.full(ratio.shape, _triple(matrix)))


def test_reorder(dtype):
    reference = NODES.astype(dtype)
    current = reference[None].copy()
    current[0, 2] += [0.5, 1, -0.25]
    original = _check(reference, TETS, current)
    reordered = _check(reference, TETS[:, [3, 0, 1, 2]], current)
    for actual, expected in zip(reordered, original, strict=True):
        _close(actual, expected, dtype)


@pytest.mark.parametrize("repeated", [False, True])
def test_zero_reference_volume(dtype, repeated):
    reference = NODES.astype(dtype)
    reference[4] = reference[0] if repeated else reference[1] + reference[2] - reference[0]
    with pytest.raises(ValueError, match="reference volume"):
        run(reference, TETS, NODES.astype(dtype)[None])


def _rotation(rng):
    quaternion = rng.normal(size=4)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion / np.linalg.norm(quaternion))
    return rotation.reshape(3, 3)


def test_random_affine(dtype):
    rng = np.random.default_rng(20261215)
    for _ in range(24):
        shape = NODES + rng.uniform(-0.25, 0.25, NODES.shape)
        reference = (shape @ _rotation(rng).T + rng.uniform(-1, 1, 3)).astype(dtype)
        matrix = _rotation(rng) @ np.diag(rng.uniform(0.5, 2, 3))
        current = (reference @ matrix.T + rng.uniform(-1, 1, 3)).astype(dtype)[None]
        gradient, _, _ = _check(reference, TETS, current)
        _close(gradient, np.broadcast_to(matrix, gradient.shape), dtype)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_batch_isolation(dtype, nenv):
    reference = NODES.astype(dtype)
    current = np.tile(reference, (nenv, 1, 1))
    current[:, :, 0] += np.arange(nenv, dtype=dtype)[:, None] * reference[:, 1] / 128
    gradient, volume, ratio = _check(reference, TETS, current)
    changed = current.copy()
    changed[-1, 3] += [0.25, -0.5, 1]
    new_gradient, new_volume, new_ratio = _check(reference, TETS, changed)
    expected = np.zeros((nenv, len(TETS)), dtype=bool)
    expected[-1] = (TETS == 3).any(axis=1)
    np.testing.assert_array_equal(new_volume, volume)
    np.testing.assert_array_equal((new_gradient != gradient).any(axis=(-2, -1)), expected)
    np.testing.assert_array_equal(new_ratio != ratio, expected)
