import numpy as np
import pytest

from neuron_sim.solver.linesearch.linesearch_bisection_candidate import bisection_candidate
from tests.scenarios.test_linesearch_frozen_interval import run_trace


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_current_search_intervals(dtype):
    trace, _ = run_trace([1.984375, 0.8125], dtype)
    rounds = []
    for _, left, right in trace[:-1]:
        lo, hi = left[:, 0], right[:, 0]
        mid = bisection_candidate(lo, hi)
        np.testing.assert_array_equal(mid, (lo + hi) * 0.5, strict=True)
        rounds.append((lo, mid))
    assert len(rounds) == 2
    lo, mid = rounds[1]
    np.testing.assert_array_equal(lo, np.array([3.984375, 2.8125], dtype), strict=True)
    np.testing.assert_array_equal(mid, np.array([3.984375, 3.8125], dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('lo', 'hi', 'expected'), [(2, 9, 5.5), (3.5, 9, 6.25), (2, 13, 7.5)],
                         ids=['base', 'change-left', 'change-right'])
def test_one_endpoint_at_a_time(dtype, lo, hi, expected):
    actual = bisection_candidate(np.array([lo], dtype), np.array([hi], dtype))
    np.testing.assert_array_equal(actual, np.array([expected], dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_add_before_halving(dtype):
    unit = np.finfo(dtype).smallest_subnormal
    actual = bisection_candidate(np.array([unit]), np.array([5 * unit], dtype))
    np.testing.assert_array_equal(actual, np.array([3 * unit], dtype), strict=True)
