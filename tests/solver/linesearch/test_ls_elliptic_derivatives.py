import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.ls_elliptic_derivatives import elliptic_derivatives
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_elliptic_search_delta import _middle_endpoint, elliptic_search_trial


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('components', [(1, 0, 0), (0, 1, -1), (1, 1, -1)], ids=['normal', 'tangent', 'mixed'])
@pytest.mark.parametrize('sign', [1, -1], ids=['forward', 'reverse'])
def test_middle_projection(dtype, components, sign):
    trial = elliptic_search_trial(dtype, sign, 0.5)
    jacobian = np.broadcast_to(np.array(components, dtype=dtype)[None, :, None], trial.data.efc_J.shape)
    friction = trial.data.contact_friction.copy()
    friction[:, 0, :2] = [0.5, 2]
    data = trial.data.replace(efc_J=jacobian, contact_friction=friction)
    direction = trial.direction * np.array([[1], [-0.5]], dtype=dtype)
    start = np.full_like(trial.start, 2)
    end = start + trial.step * direction
    ctx = init_context(trial.model, data, end)
    residual = end.astype(np.float64) * components - data.efc_aref
    _, force = _middle_endpoint(residual, friction[:, 0, :2].astype(np.float64), 0.5, data.efc_D[:, 0].astype(float))
    assert_fields({'efc_force': ctx.efc_force}, {'efc_force': force}, 'solve_newton@training', dtype=dtype)

    rate = direction * components
    hessian = ctx.h[:, 0, :3, :3]
    expected_first = -(force * rate).sum(axis=1)
    expected_second = np.einsum('ei,eij,ej->e', rate, hessian, rate)
    first, second = elliptic_derivatives(trial.model, data, start, direction, trial.step)
    for actual, expected in ((first, expected_first), (second, expected_second)):
        assert actual.dtype == dtype
        np.testing.assert_array_max_ulp(actual, expected.astype(dtype), maxulp=4)
    if all(components):
        uncoupled = expected_second - 2 * rate[:, 0] * (hessian[:, 0, 1:] * rate[:, 1:]).sum(axis=1)
        assert np.all(np.abs(second - uncoupled) > 0.1 * expected_second)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [1, -1])
def test_descent_against_relative_cost(dtype, sign):
    trial = elliptic_search_trial(dtype, sign, 0.5)
    for step, force in ((0, trial.start_force), (trial.step, trial.end_force)):
        ctx = init_context(trial.model, trial.data, trial.start + step * trial.direction)
        assert_fields({'efc_force': ctx.efc_force}, {'efc_force': force}, 'solve_newton@training', dtype=dtype)
        first, _ = elliptic_derivatives(trial.model, trial.data, trial.start, trial.direction, step)
        total_slope = first + step * trial.direction[:, 0]**2
        np.testing.assert_array_equal(np.sign(total_slope), np.sign(trial.delta))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_top_and_bottom(dtype):
    trial = elliptic_search_trial(dtype, 1, 0.5)
    residual = np.array([[128, 1, 2], [-128, 4, 8]], dtype=dtype)
    data = trial.data.replace(efc_aref=-residual)
    rate = data.efc_J[:, :, 0] * trial.direction
    end = residual + trial.step * rate
    assert np.all(np.abs(end[:, 0]) > np.linalg.norm(end[:, 1:], axis=1))
    first, second = elliptic_derivatives(trial.model, data, trial.start, trial.direction, trial.step)
    np.testing.assert_array_equal(first, [0, (data.efc_D[1] * end[1] * rate[1]).sum()])
    np.testing.assert_array_equal(second, [0, (data.efc_D[1] * rate[1]**2).sum()])
