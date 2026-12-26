"""Exact CG segment packets for the no-island, mass-preconditioned MuJoCo 4.1.0 path."""

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.primitives.chol import reference as _chol


def _matvec(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def gradient_case(dtype):
    """Return (inputs, expected), with dense M[env, dof, dof] and vectors[env, dof]."""
    matrix = np.array([[[4, 2], [2, 5]], [[1, -1], [-1, 5]]], dtype=dtype)
    qacc = np.array([[2, 1], [-1, 2]], dtype=dtype)
    smooth = np.array([[5.5, 8], [-2, 5]], dtype=dtype)
    mgrad = np.array([[1, -1], [2, 1]], dtype=dtype)
    grad = _matvec(matrix, mgrad)
    constraint = _matvec(matrix, qacc) - smooth - grad
    return (dict(M=matrix, qacc=qacc, qfrc_smooth=smooth, qfrc_constraint=constraint),
            dict(grad=grad, Mgrad=mgrad))


def reconstruct(M, qacc, qfrc_smooth, qfrc_constraint):
    """Replay only from the four segment inputs, factoring the original mass matrix."""
    grad = _matvec(M, qacc) - qfrc_smooth - qfrc_constraint
    lower, failed = _chol.factor(M)
    assert not failed.any()
    return dict(grad=grad, Mgrad=_chol.solve(lower, grad))


def _check(actual, expected, field):
    np.testing.assert_array_equal(actual[field], expected[field], strict=True, err_msg=field)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reconstruct(dtype):
    inputs, expected = gradient_case(dtype)
    actual = reconstruct(**inputs)
    for field in ('grad', 'Mgrad'):
        _check(actual, expected, field)
    np.testing.assert_array_equal(_matvec(inputs['M'], actual['Mgrad']), actual['grad'], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_force_balance(dtype):
    inputs, expected = gradient_case(dtype)
    np.testing.assert_array_equal(expected['grad'], [[2, -3], [1, 3]])
    assert_fields(inputs, {'qfrc_constraint': [[2.5, 4.], [-2., 3.]]}, 'solve_cg@training', dtype=dtype)
    total = np.array([[10, 9], [-3, 11]], dtype=dtype)
    smooth = total - inputs['qfrc_constraint'] - expected['grad']
    assert_fields({'qfrc_smooth': smooth}, {'qfrc_smooth': inputs['qfrc_smooth']}, 'acceleration', dtype=dtype)
    np.testing.assert_array_equal(smooth, inputs['qfrc_smooth'], strict=True)
    lower, failed = _chol.factor(inputs['M'])
    assert not failed.any()
    assert_fields({'qacc': _chol.solve(lower, total)}, {'qacc': inputs['qacc']}, 'solve_cg@training', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fault', ['diagonal', 'constraint_sign', 'shared_rhs'])
def test_reject_wrong_mgrad(dtype, fault):
    inputs, expected = gradient_case(dtype)
    matrix = inputs['M']
    rhs = expected['grad']
    if fault == 'diagonal':
        matrix = matrix * np.eye(matrix.shape[-1], dtype=dtype)
    elif fault == 'constraint_sign':
        inputs['qfrc_constraint'] *= -1
        rhs = _matvec(matrix, inputs['qacc']) - inputs['qfrc_smooth'] - inputs['qfrc_constraint']
    else:
        rhs = np.broadcast_to(rhs[:1], rhs.shape)
    lower, failed = _chol.factor(matrix)
    assert not failed.any()
    actual = dict(Mgrad=_chol.solve(lower, rhs))
    with pytest.raises(AssertionError, match='Mgrad'):
        _check(actual, expected, 'Mgrad')
