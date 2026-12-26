from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_friction_derivatives import search_friction_derivatives
from neuron_sim.solver.core.solver_common.reference import update_constraint
from tests.support import compiled
from tests.solver.linesearch.test_solver_linesearch import check, scalar_problem


def _wrapper(group, rows):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import frictionloss_trial_derivatives as _frictionloss_trial_derivatives

    cx = _conv.Context(group)
    inputs = [cx.temp(size, 1) for size in (rows, rows, 1, rows, rows)]
    slope, curvature = _frictionloss_trial_derivatives.emit(cx, *inputs)
    assert cx.live == 4 * group * (6 * rows + 1)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    first, second = slope.slot, curvature.slot

    @nki.jit
    def kernel(jar, jv, alpha, weight, loss):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((jar, jv, alpha, weight, loss)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        slope_out = nl.ndarray(shapes[first], nl.float32, buffer=nl.shared_hbm)
        curvature_out = nl.ndarray(shapes[second], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=slope_out, src=slots[first])
        nisa.dma_copy(dst=curvature_out, src=slots[second])
        return slope_out, curvature_out

    return kernel, cx.peak, cx.instructions


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_trial_rows(count, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    index = np.arange(count)
    group = (count + 127) // 128
    alpha = np.array([0., 2.25, -2.25, 0., 3., 3., .25], np.float32)[index % 7]
    reverse = np.where(np.isin(index % 7, [2, 3, 5]), -1, 1).astype(np.float32)
    scale = (1 + index // 7 % 4).astype(np.float32)[:, None]
    weight = np.broadcast_to(np.array([2., .5, 4.], np.float32), (count, 3)).copy()
    loss = scale * np.array([3., 1., 2.], np.float32)
    bound = loss / weight
    jar = bound * np.array([-2., 0., 2.], np.float32)
    jv = reverse[:, None] * bound * np.array([1., -2., 1.], np.float32)
    fields = jar, jv, alpha, weight, loss
    lanes = np.arange(128 * group) % count
    args = [field[lanes].reshape(128, group, -1, 1) for field in fields]
    kernel, peak, instructions = _wrapper(group, jar.shape[1])
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert all(out.shape == args[0].shape and out.dtype == np.float32 for out in outputs)
    slope, curvature = [out.reshape(-1, jar.shape[1])[:count] for out in outputs]

    model, data, ctx = scalar_problem(jar.ravel(), np.zeros(jar.size), np.float64)
    data = data.replace(efc_D=weight.astype(np.float64).reshape(-1, 1),
                        efc_frictionloss=loss.astype(np.float64).reshape(-1, 1))

    def force(step):
        residual = jar + step[:, None] * jv
        return update_constraint(model, data, replace(ctx, Jaref=residual.reshape(-1, 1))).efc_force.reshape(jar.shape)

    step = alpha.astype(np.float64)
    delta = 1 / 16
    trial_force = force(step)
    check(-slope / jv, trial_force, 'efc_force')
    check(-curvature * delta / jv, force(step + delta) - trial_force, 'efc_force')
    expected = search_friction_derivatives(*fields)
    for actual, reference in zip((slope, curvature), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
