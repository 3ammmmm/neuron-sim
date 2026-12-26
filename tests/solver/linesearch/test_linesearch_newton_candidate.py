from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.solver.linesearch.linesearch_newton_candidate.reference import newton_candidate
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from tests.solver.linesearch.test_solver_linesearch import scalar_problem
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path_factory, monkeypatch):
    from neuron_sim.solver.linesearch.linesearch_newton_candidate import kernel as segment
    from tests.support import kernel_contract_checks as _testing

    def run(alpha, slope, curvature):
        expected = newton_candidate(alpha, slope, curvature)
        group = (alpha.size + 127) // 128
        kernel = segment.build(G=group)
        args = tuple(np.pad(field, (0, 128 * group - alpha.size), constant_values=field[0]).reshape(shape)
                     for field, shape in zip((alpha, slope, curvature), kernel.shapes, strict=True))
        if request.param == 'nki':
            with _testing.simulator_only():
                output = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            folder = tmp_path_factory.mktemp('newton_candidate')
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert output.shape == (128, group, 1, 1)
        actual = output.ravel()[:alpha.size]
        np.testing.assert_array_equal(actual, expected, strict=True)
        return actual

    return run


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_evaluated_points(check, nenv):
    alpha = np.arange(nenv, dtype=np.float32) + .5
    slope = np.resize(np.array([3, -5, 0, 2.**-55], np.float32), nenv)
    curvature = np.resize(np.array([2, 4, mujoco.mjMINVAL, 2.**-54], np.float32), nenv)
    before = check(alpha, slope, curvature)
    if nenv > 1:
        assert before[2] == alpha[2]
    if nenv == 129:
        alpha[-1] += .25
        after = check(alpha, slope, curvature)
        np.testing.assert_array_equal(after[:-1], before[:-1])
        assert after[-1] - before[-1] == .25


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch.linesearch_newton_candidate import kernel as segment
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(segment.BINDING.segment, 'constraints') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment.BINDING.segment, 'constraints', group) > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('direction', 'alpha'), [pytest.param(0, 2, id='zero'),
                                                  pytest.param(1e-9, 2e9, id='small'),
                                                  pytest.param(1, 2, id='ordinary')])
def test_newton_candidate(dtype, direction, alpha):
    model, data, ctx = scalar_problem([4], [2], dtype, iterations=1, equality=True)
    ctx = replace(ctx, search=np.full_like(ctx.search, direction))
    mv = mul_m(model, data, ctx.search)
    jv = np.einsum('erv,ev->er', data.efc_J, ctx.search)
    evaluate, _ = _prepare(model, data, ctx, mv, jv)
    point = evaluate(np.full_like(ctx.cost, alpha))
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        candidate = newton_candidate(point.alpha, point.deriv_0, point.deriv_1)
    assert candidate.dtype == dtype
    if direction == 0:
        np.testing.assert_array_equal(point.deriv_0, 0)
        np.testing.assert_array_equal(point.deriv_1, dtype(mujoco.mjMINVAL))
        np.testing.assert_array_equal(candidate, point.alpha)
        return

    if direction == 1e-9:
        assert 0 < point.deriv_1.item() < mujoco.mjMINVAL
    else:
        assert point.deriv_1.item() > mujoco.mjMINVAL
    mass, jacobian, weight = data.M.item(), data.efc_J.item(), data.efc_D.item()
    optimum = (data.qfrc_smooth.item() + weight * jacobian * data.efc_aref.item()) / (mass + weight * jacobian**2)
    qacc = ctx.qacc + candidate[:, None] * ctx.search
    assert_fields({'qacc': qacc}, {'qacc': [[optimum]]}, 'solve_newton@training', dtype=dtype)
