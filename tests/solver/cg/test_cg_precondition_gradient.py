"""Mass-preconditioned CG gradient of the kernel against the reconstructed reference, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from neuron_sim.rigid.core.factor_m.reference import factor
from tests.primitives.test_cg_preconditioned_gradient import reconstruct


def _caller(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_precondition_gradient as precondition
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    cx.model = model
    lower, inverse, first, second = [cx.temp(rows, 1) for rows in (model.nC, model.nv, model.nv, model.nv)]
    results = [precondition.emit(cx, lower, inverse, grad) for grad in (first, second)]
    assert cx.instructions['DMA'] == 0
    assert cx.live == 4 * group * (model.nC + 5 * model.nv)
    assert cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(tile.slot for tile in results)

    @nki.jit
    def caller(lower, inverse, first, second):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((lower, inverse, first, second)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return caller, cx.peak


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 2)])
def test_precondition(nenv, group, compiled, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model = loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body><joint/><geom size=".1"/><body><joint/><geom size=".1"/></body></body>
        </worldbody></mujoco>'''))
    lanes = np.arange(nenv) % 2
    matrix = np.array([[[4, 2], [2, 5]], [[1, -1], [-1, 5]]], np.float32)[lanes]
    qacc = np.array([[2, 1], [-1, 2]], np.float32)[lanes]
    smooth = np.array([[5.5, 8], [-2, 5]], np.float32)[lanes]
    constraint = np.array([[2.5, 4], [-2, 3]], np.float32)[lanes]
    changed = constraint.copy()
    changed[:, 0] += np.arange(1, nenv + 1, dtype=np.float32) / 4
    gradients = [(matrix @ qacc[..., None])[..., 0] - smooth - force for force in (constraint, changed)]
    references = [reconstruct(matrix, qacc, smooth, force)['Mgrad'] for force in (constraint, changed)]
    np.testing.assert_array_equal(references[0], np.array([[1, -1], [2, 1]])[lanes])

    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    lower, inverse = factor(model, matrix[:, rows, model.M_colind])
    inputs = [np.pad(np.ascontiguousarray(field), ((0, 128 * group - nenv), (0, 0))).reshape(128, group, -1, 1)
              for field in (lower, inverse, *gradients)]
    kernel, peak = _caller(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*inputs)

    floor, tol = metrics.Tolerances.load().lookup('solve_m', 'solve_m_residual', 'kernel')
    for output, grad, want in zip(outputs, gradients, references, strict=True):
        assert output.shape == (128, group, model.nv, 1) and output.dtype == np.float32
        actual = output.reshape(-1, model.nv)[:nenv]
        _testing.assert_kernel_fields('solve_m', '*', {'qacc_smooth': actual}, {'qacc_smooth': want})
        residual = metrics.backward_error(matrix, actual, grad)
        result = metrics.check_array('solve_m_residual', residual, np.zeros_like(residual), floor,
                                     max(tol, 4 * model.nv * metrics.EPS32), np.float64)
        assert result.ok, result.line()
    np.testing.assert_array_equal(outputs[0].reshape(-1, model.nv)[:nenv], references[0], strict=True)
