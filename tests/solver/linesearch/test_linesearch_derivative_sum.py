import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.linesearch_derivative_sum.reference import linesearch_derivative_sum
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, slope, curvature, dtype):
    for derivative, expected in zip(actual, (slope, curvature), strict=True):
        np.testing.assert_array_equal(derivative, np.array(expected, dtype=dtype), strict=True)


@pytest.mark.parametrize('alpha,linear', [(-1, 4), (-3, 0)], ids=['trial', 'cancellation'])
def test_reference_equality_candidate(dtype, alpha, linear):
    """At -1 the cost is 5 + 4t + t²; at -3 it is 1 + t² (t relative to trial)."""
    model, data, ctx = scalar_problem([4], [2], dtype, iterations=1, equality=True)
    result = linesearch(model, data, ctx)
    assert_fields({'qacc': result.qacc}, {'qacc': [[1.0]]}, 'solve_newton@training', dtype=dtype)
    direction = ctx.search
    mv = (data.M @ direction[..., None])[..., 0]
    jv = (data.efc_J @ direction[..., None])[..., 0]
    mass_slope = (direction * (ctx.Ma - data.qfrc_smooth + alpha * mv)).sum(axis=1)
    row_slope = data.efc_D * (ctx.Jaref + alpha * jv) * jv
    actual = linesearch_derivative_sum(mass_slope, (direction * mv).sum(axis=1), row_slope,
                                      data.efc_D * jv**2, data.efc_active)
    check(actual, [linear], [2], dtype)


@pytest.mark.parametrize('nrow', [0, 3], ids=['empty', 'masked'])
def test_mass_only(dtype, nrow):
    slope = np.full((2, nrow), 11, dtype=dtype)
    curvature = np.full_like(slope, 13)
    actual = linesearch_derivative_sum(np.array([-3, 4], dtype), np.array([2, 8], dtype),
                                      slope, curvature, np.zeros(slope.shape, dtype=bool))
    check(actual, [-3, 4], [2, 8], dtype)


def test_toggle_one_row(dtype):
    """Local costs: (1+t)²/2 + (2-t)² + (3+2t)²/2 and (t-2)²/2 + (1-t)²/2."""
    terms = (np.array([1, -2], dtype), np.ones(2, dtype),
             np.array([[-4, 6], [-1, 11]], dtype), np.array([[2, 4], [1, 9]], dtype))
    active = np.array([[True, True], [True, False]])
    before = linesearch_derivative_sum(*terms, active)
    check(before, [3, -3], [7, 2], dtype)
    active[0, 1] = False
    after = linesearch_derivative_sum(*terms, active)
    check(after, [-3, -3], [3, 2], dtype)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def evaluate(request, tmp_path_factory):
    from neuron_sim.solver.linesearch.linesearch_derivative_sum import kernel as derivatives
    from tests.support import kernel_contract_checks as _testing

    def run(mass_slope, mass_curvature, row_slope, row_curvature, active):
        terms = (mass_slope, mass_curvature, row_slope, row_curvature, active)
        expected = linesearch_derivative_sum(*terms)
        count = mass_slope.size
        kernel = derivatives._build(active.shape[1], (count + 127) // 128)
        fields = dict(zip(kernel.reads, terms, strict=True))
        data = make_data_class(kernel.reads)(nenv=count, dtype=np.float32, **fields)
        args, = kernel.batches(data)
        if request.param == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs, seconds, counts = compile_program(kernel, args, tmp_path_factory.mktemp('derivative_sum'))
        for output in outputs:
            assert output.shape == (128, kernel.G, 1, 1)
        actual = tuple(output.ravel()[:count] for output in outputs)
        check(actual, *expected, np.float32)
        return actual

    return run


@pytest.mark.parametrize('count,rows', [(1, 0), (2, 3), (7, 3), (129, 3), (2048, 3)])
def test_masks(evaluate, count, rows):
    env = np.arange(count, dtype=np.float32)
    slopes = np.stack((env + 4, -env - 3.5, env - 7), axis=1)[:, :rows]
    curvatures = np.stack((env + 2, env + 3, env + 5), axis=1)[:, :rows]
    active = np.stack((env % 3 != 0, env % 3 == 2, env % 4 == 2), axis=1)[:, :rows]
    evaluate(env - 3, env + 8, slopes, curvatures, active)


def test_kernel_equality_candidate(evaluate):
    _, data, ctx = scalar_problem([4, 4], [2, 2], np.float32, equality=True)
    alpha = np.array([[-1], [-3]], np.float32)
    mv = data.M * ctx.search
    jv = (data.efc_J @ ctx.search[..., None])[..., 0]
    slope, curvature = evaluate((ctx.search * (ctx.Ma - data.qfrc_smooth + alpha * mv)).sum(axis=1),
                                (ctx.search * mv).sum(axis=1), data.efc_D * (ctx.Jaref + alpha * jv) * jv,
                                data.efc_D * jv**2, data.efc_active)
    check((slope, curvature), [4, 0], [2, 2], np.float32)
    optimum = ctx.qacc + (alpha - (slope / curvature)[:, None]) * ctx.search
    assert_fields({'qacc': optimum}, {'qacc': [[1.], [1.]]}, 'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('field', ['slope', 'curvature'])
def test_one_active_component(evaluate, field):
    mass_slope, mass_curvature = np.array([[1, -2], [3, 5]], np.float32)
    slopes = np.array([[-4, 6], [99, -3]], np.float32)
    curvatures = np.array([[2, 4], [79, 1]], np.float32)
    active = np.array([[True, True], [False, True]])
    terms = (mass_slope, mass_curvature, slopes, curvatures, active)
    before = evaluate(*terms)
    changed = slopes if field == 'slope' else curvatures
    changed[1, 1] += .5
    after = evaluate(*terms)
    delta = tuple(new - old for old, new in zip(before, after, strict=True))
    check(delta, [0, .5 if field == 'slope' else 0], [0, .5 if field == 'curvature' else 0], np.float32)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch.linesearch_derivative_sum import kernel as derivatives
    from tests.support import kernel_contract_checks as _testing

    segment = derivatives.BINDING.segment
    seconds = _testing.check_compiles(segment, 'constraints')
    assert seconds > 0
    for group in (1, 2, 4):
        peak = _testing.check_capacity(segment, 'constraints', group)
        assert peak > 0
