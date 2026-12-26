from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_frictionloss_delta import search_frictionloss_delta
from neuron_sim.solver.core.solver_common.reference import update_constraint
from tests.solver.linesearch.test_solver_linesearch import check, scalar_problem


def _wrapper(group, rows):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import ls_loss_delta as _ls_loss_delta

    cx = _conv.Context(group)
    inputs = [cx.temp(size, 1) for size in (rows, rows, 1, rows, rows)]
    result = _ls_loss_delta.emit(cx, *inputs).slot
    assert cx.live == 4 * group * (5 * rows + 1)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(jar, jv, alpha, weight, loss):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((jar, jv, alpha, weight, loss)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return kernel, cx.peak


def _run(fields, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    count, rows = fields[0].shape
    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count
    args = [field[lanes].reshape(128, group, -1, 1) for field in fields]
    kernel, peak = _wrapper(group, rows)
    if level == 1:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    else:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
    assert output.shape == args[0].shape and output.dtype == np.float32
    return output.reshape(-1, rows)[:count]


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('count,zero_only', [(1, False), (7, False), (129, False), (2, True)],
                         ids=['single', 'mixed', 'multi_partition_group', 'zero_step'])
def test_row_delta(count, zero_only, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    index = np.arange(count)
    weight = np.array([[2, .5], [4096, 1024]], np.float32)[index % 2]
    loss = np.array([[3, 1], [2048, 3072]], np.float32)[index % 2]
    signed_bound = loss / weight * np.array([1, -1], np.float32)
    cases = np.array([[.25, -.75], [1.5, 2.25], [.5, 1.75], [2.5, .25], [-2.5, 1.75], [2.5, -1.75]], np.float32)
    case = index // 2 % len(cases) if count >= 12 else index % len(cases)
    if zero_only:
        case.fill(5)
    start, end = cases[case].T
    jar = start[:, None] * signed_bound
    jv = (end - start)[:, None] * signed_bound
    alpha = np.where(case == 5, 0., 1 + .25 * (index % 2)).astype(np.float32)
    fields = jar, jv, alpha, weight, loss
    actual = _run(fields, level, tmp_path)
    expected = search_frictionloss_delta(*fields)
    _testing.assert_kernel_fields('solve_newton@training', None, {'solver_cost': actual}, {'solver_cost': expected})

    model, data, ctx = scalar_problem(np.zeros(jar.size), np.zeros(jar.size), np.float64)
    data = data.replace(efc_D=weight.astype(np.float64).reshape(-1, 1),
                        efc_frictionloss=loss.astype(np.float64).reshape(-1, 1))

    def cost(residual):
        return update_constraint(model, data, replace(ctx, Jaref=residual.reshape(-1, 1))).cost.reshape(jar.shape)

    origin = jar.astype(np.float64)
    reference = cost(origin + alpha.astype(np.float64)[:, None] * jv) - cost(origin)
    check(actual, reference, 'solver_cost')
    np.testing.assert_array_equal(actual[alpha == 0], np.zeros_like(jar[alpha == 0]))
