from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.cg.test_cg_gradient_stop import check as check_gradient


def _caller(group, nv, tolerance):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_stop_trace as _cg_stop_trace
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(rows, 1) for rows in (nv, nv, 1)]
    result = _cg_stop_trace.emit(cx, *inputs, tolerance)
    assert cx.live == 4 * group * (2 * nv + 2)
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(diag, grad, gain):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((diag, grad, gain)):
            nisa.dma_copy(dst=slots[index], src=field)
        _cg_stop_trace.execute_ops(slots, ops)
        out = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[dest])
        return out

    return kernel, cx.peak


MIXED = [(8, 4, 3, -4, 0), (2, 2, 3, -4, 0), (2, 2, 0, -3, 0), (2, 2, 3, -4, 2),
         (2, 2, 3, -4, 4), (2, 2, 3, -4, -1), (2, 2, 0, 0, 1)]


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('rows,nenv,tolerance', [
    pytest.param(MIXED, 129, 1., id='mixed'),
    pytest.param([(4, 4, 3, 4, 5)], 1, .625, id='equal'),
    pytest.param([(.5, .5, 11, 60, 0), (.5, .5, 10, 60, 0)], 2, 61., id='norm_rounding'),
    pytest.param(MIXED, 7, 0., id='disabled'),
    pytest.param([(1e-17, 1e-17, 3e-16, 0, 0), (0, 0, 8e-16, 0, 0),
                  (1e-17, 1e-17, 8e-16, 0, 2e-16)], 3, .5, id='floor'),
])
def test_stop(rows, nenv, tolerance, backend, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG"/><statistic meaninertia="1"/>
        <worldbody><body><joint/><geom size=".1"/><body><joint/><geom size=".1"/></body>
        </body></worldbody></mujoco>''')
    values = np.asarray(rows, dtype=np.float32)[np.arange(nenv) % len(rows)]
    diag, grad, gain = values[:, :2], values[:, 2:4], values[:, 4]
    mass = np.array([np.diag(row) for row in diag])
    gradient_bit = check_gradient(model, np.float32, mass, grad, tolerance)
    scaled_gain = gain * np.reciprocal(np.maximum(diag.sum(axis=1), np.float32(mujoco.mjMINVAL)))
    expected = gradient_bit | ((scaled_gain > 0) & (scaled_gain < tolerance))
    if nenv == 129:
        np.testing.assert_array_equal(expected[:7], [True, False, True, True, False, False, True])
        assert mujoco.mju_norm(grad[0].astype(float)) / (model.nv * model.stat.meaninertia) >= tolerance

    group = (nenv + 127) // 128
    lanes = np.minimum(np.arange(128 * group), nenv - 1)
    args = [np.ascontiguousarray(field[lanes]).reshape(128, group, -1, 1) for field in (diag, grad, gain)]
    kernel, peak = _caller(group, model.nv, model.opt.tolerance)
    if backend == 'trn2':
        actual, seconds, counts = compile_program(SimpleNamespace(function=kernel), args, tmp_path)
    else:
        with _testing.simulator_only():
            actual = nki.simulate(kernel)(*args)
    np.testing.assert_array_equal(actual, expected[lanes].astype(np.float32).reshape(128, group, 1, 1), strict=True)
