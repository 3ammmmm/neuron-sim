import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float32, np.float64])
def problem(request):
    dtype = request.param
    mass = np.array([[[3, 1], [1, 2]], [[2, -1], [-1, 3]], [[1, 0], [0, 1]]], dtype=dtype)
    offset = np.array([[2, 1], [1, 2], [-3, 4]], dtype=dtype)
    search = np.array([[1, -2], [1, 1], [0, 0]], dtype=dtype)
    return mass, offset, search


@pytest.mark.parametrize(('steps', 'expected_slope'), [
    ((0, 0, 0), (-1, 5, 0)),
    ((-0.5, 0.25, 2), (-4.5, 5.75, 0)),
    ((1, -2, -1), (6, -1, 0)),
])
def test_exact_derivatives(problem, steps, expected_slope):
    """The three M @ search vectors are (1,-3), (1,2), and (0,0)."""
    alpha = np.array(steps, dtype=problem[0].dtype)
    slope, curvature = search_mass_derivatives(*problem, alpha)
    np.testing.assert_array_equal(slope, np.array(expected_slope, dtype=alpha.dtype), strict=True)
    np.testing.assert_array_equal(curvature, np.array([7, 3, 0], dtype=alpha.dtype), strict=True)


def test_reconstruct_relative_cost(problem):
    alpha = np.array([0.25, -0.5, 1], dtype=problem[0].dtype)
    slope, curvature = search_mass_derivatives(*problem, alpha)
    linear = slope - alpha * curvature
    quadratic = curvature / 2
    for step in (-1.5, 0, 0.5, 2):
        trial = np.full_like(alpha, step)
        reconstructed = trial * linear + trial**2 * quadratic
        expected = search_mass_delta(*problem, trial)
        testing.assert_fields({'solver_cost': reconstructed}, {'solver_cost': expected},
                              'solve_newton@training', dtype=alpha.dtype)
