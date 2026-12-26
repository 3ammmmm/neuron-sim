import numpy as np
import pytest

from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from tests.primitives.test_chol import _assert_close, check_residual, compile_and_simulate, spd_inputs


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_coupled_directions(dtype):
    matrix = np.array([[[4, 2], [2, 2]], [[4, -2], [-2, 2]]], dtype=dtype)
    expected = np.array([[2, -2], [2, 2]], dtype=dtype)
    grad = -(matrix @ expected[..., None])[..., 0]
    np.testing.assert_array_equal(grad[0], grad[1])
    matrix.flags.writeable = grad.flags.writeable = False

    direction = newton_direction(matrix, grad)
    assert direction.dtype == dtype
    np.testing.assert_array_equal(direction, expected)
    np.testing.assert_array_equal((matrix @ direction[..., None])[..., 0], -grad)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dense_reference(dtype):
    rng = np.random.default_rng(48)
    sample = rng.normal(size=(7, 6, 6)).astype(dtype)
    matrix = sample @ sample.swapaxes(1, 2) + 6 * np.eye(6, dtype=dtype)
    grad = rng.normal(size=(7, 6)).astype(dtype)
    rhs = -grad[..., None]
    direction = newton_direction(matrix, grad)
    assert direction.dtype == dtype and direction.shape == grad.shape
    _assert_close(direction, np.linalg.solve(matrix, rhs)[..., 0])
    if dtype == np.float32:
        check_residual(matrix, direction[..., None], rhs, 'float32')
    else:
        _assert_close(matrix @ direction[..., None], rhs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_and_reversed_gradient(dtype):
    matrix = np.array([[[2, 1], [1, 3]]], dtype=dtype)
    grad = np.array([[3, -2]], dtype=dtype)
    direction = newton_direction(matrix, grad)
    assert np.all(np.sum(grad * direction, axis=1) < 0)
    np.testing.assert_array_equal(newton_direction(matrix, -grad), -direction)
    zero = np.zeros_like(grad)
    np.testing.assert_array_equal(newton_direction(matrix, zero), zero)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,size,group', [(1, 1, 1), (7, 2, 1), (129, 6, 2)])
def test_direction(level, nenv, size, group, tmp_path):
    import nki

    from neuron_sim.solver.newton_directions.newton_direction import kernel
    from tests.support import kernel_contract_checks as _testing

    matrix, rhs = spd_inputs(size, 1, 128 * group, seed=148 + size)
    grad = rhs[..., 0]
    if nenv >= 4:
        matrix[:4] = np.eye(size, dtype='f')
        matrix[:4, :2, :2] = [[4, 2], [2, 2]]
        matrix[1, 0, 1] = matrix[1, 1, 0] = -2
        grad[:4] = 0
        grad[:3, 0] = [-4, -4, 4]
    original = matrix[:nenv].copy()
    gradient = grad[:nenv].copy()
    expected = newton_direction(original, gradient)
    packed_h = matrix.reshape(128, group, size, size)
    packed_grad = grad.reshape(128, group, size)
    program = kernel.build(nv=size, G=group)
    if level == 'trn2':
        actual = compile_and_simulate(program, packed_h, packed_grad, tmp_path)
    else:
        with _testing.simulator_only():
            actual = nki.simulate(program.function)(packed_h, packed_grad)
    assert actual.shape == packed_grad.shape and actual.dtype == np.float32
    direction = actual.reshape(-1, size)[:nenv]
    np.testing.assert_array_equal(matrix[:nenv], original)
    np.testing.assert_array_equal(grad[:nenv], gradient)
    _assert_close(direction, expected)
    check_residual(original, direction[..., None], -gradient[..., None], 'kernel')
    nonzero = gradient.any(axis=1)
    assert np.all((gradient[nonzero] * direction[nonzero]).sum(axis=1) < 0)
    if nenv >= 4:
        np.testing.assert_array_equal(direction[:4, :2], [[2, -2], [2, 2], [-2, 2], [0, 0]])
        np.testing.assert_array_equal(direction[2], -direction[0])
        np.testing.assert_array_equal(direction[3], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('_newton_direction', 'humanoid', group) > 0
