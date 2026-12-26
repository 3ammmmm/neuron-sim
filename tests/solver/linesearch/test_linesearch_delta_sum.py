from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path_factory, monkeypatch):
    from neuron_sim.solver.linesearch import linesearch_delta_sum as _linesearch_delta_sum
    from tests.support import kernel_contract_checks as _testing

    def run(mass, rows, active):
        expected = search_delta_sum(mass, rows, active)
        group = (mass.size + 127) // 128
        kernel = _linesearch_delta_sum._build(rows.shape[1], group)
        args = []
        for field, shape, dtype in zip((mass, rows, active)[:len(kernel.shapes)], kernel.shapes,
                                       kernel.dtypes, strict=True):
            padded = np.zeros((128 * group, *field.shape[1:]), dtype)
            padded[:mass.size] = field
            args.append(padded.reshape(shape))
        if request.param == 'nki':
            with _testing.simulator_only():
                output = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            folder = tmp_path_factory.mktemp('delta_sum')
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert output.shape == (128, group, 1, 1)
        actual = output.ravel()[:mass.size]
        np.testing.assert_array_equal(actual, expected, strict=True)
        return actual

    return run


@pytest.mark.parametrize('mass,rows,active', [
    pytest.param([3, -2.5], [[], []], [[], []], id='mass-only'),
    pytest.param([1.5], [[64, -8]], [[False, False]], id='inactive'),
    pytest.param([-4], [[8, -3.75]], [[True, True]], id='cancellation'),
    pytest.param([1, -1], [[-4, 64, .5], [-32, 4, -.5]], [[True, False, True], [False, True, True]], id='masks'),
])
def test_components(check, mass, rows, active):
    check(np.array(mass, np.float32), np.array(rows, np.float32), np.array(active, bool))


@pytest.mark.parametrize('step', [-3, 3])
def test_equality_trial(check, step):
    _, data, ctx = scalar_problem([4, -4], [2, -2], np.float32, iterations=0, equality=True)
    displacement = step * ctx.search
    mass = displacement * (data.M * (ctx.qacc + displacement / 2) - data.qfrc_smooth)
    jac = data.efc_J[:, :, 0]
    change = jac * displacement
    rows = data.efc_D * change * (jac * ctx.qacc - data.efc_aref + change / 2)
    actual = check(mass[:, 0], rows, data.efc_active)
    np.testing.assert_array_equal(actual, [step**2 + 6 * step, step**2 - 6 * step])


def test_tail_perturbation(check):
    mass = np.arange(129, dtype=np.float32) - 64
    rows = np.stack((mass + .25, 3 - mass), axis=1)
    active = np.stack((mass % 3 != 0, mass % 2 != 0), axis=1)
    before = check(mass, rows, active)
    rows[-1, 0] += .125
    after = check(mass, rows, active)
    np.testing.assert_array_equal(after[:-1], before[:-1])
    assert after[-1] - before[-1] == .125


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import linesearch_delta_sum as _linesearch_delta_sum
    from tests.support import kernel_contract_checks as _testing

    segment = _linesearch_delta_sum.BINDING.segment
    assert _testing.check_compiles(segment, 'constraints') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'constraints', group) > 0
