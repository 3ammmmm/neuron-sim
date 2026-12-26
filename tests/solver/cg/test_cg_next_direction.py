from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from tests.support import compiled as compiled_support


def _wrapper(group, dofs):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver

    cx = _conv.Context(group)
    inputs = [cx.temp(dofs, 1) for _ in range(5)]
    beta, direction = _cg_next_direction.emit(cx, *inputs)
    assert cx.live == 4 * group * (6 * dofs + 1)
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = beta.slot, direction.slot

    @nki.jit
    def kernel(grad, gradold, Mgrad, Mgradold, search):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((grad, gradold, Mgrad, Mgradold, search)):
            nisa.dma_copy(dst=slots[index], src=source)
        _solver.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return kernel, cx


def _inputs(nenv, swap, dense=False):
    if dense:
        rng = np.random.default_rng(145)
        grad, Mgrad, Mgradold = rng.integers(-4, 5, size=(3, nenv, 4)).astype(np.float32)
        search = rng.choice([-1., 1.], size=grad.shape).astype(np.float32)
        return grad, grad - search, Mgrad, Mgradold, search
    cases = np.array([
        [(-1, 2), (-2, 2), (0, 3), (-1, 3), (2, 0)],
        [(1, 2), (1, 2), (3, 4), (1, 2), (2, 1)],
        [(128, 0), (127, 0), (128, 0), (127, 0), (2, 0)],
        [(1/256, 0), (0, 0), (512, 0), (0, 0), (2, 0)],
        [(1, -2**24), (-2**24, 0), (0, -1), (0, 0), (1, 1)],
        [(0, 0), (1, 2), (2, 3), (-1, 0), (0, 0)],
        [(1, 0), (2, 1), (2, 0), (1, 0), (1, 1)],
    ], dtype=np.float32)
    fields = list(cases[np.arange(nenv) % len(cases)].transpose(1, 0, 2))
    if swap:
        swapped = fields[-1].copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        fields[-1] = swapped
    return fields


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,group,swap,dense', [(1, 1, False, False), (129, 2, False, False),
                                                  (7, 1, True, False), (23, 1, False, True)],
                         ids=['ordinary', 'mixed', 'swapped', 'dense'])
def test_direction(nenv, group, swap, dense, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    fields = _inputs(nenv, swap, dense)
    expected = cg_search_direction(*fields)
    if swap:
        assert np.any(expected[1][0] != cg_search_direction(*_inputs(nenv, False))[1][0])
    dofs = fields[0].shape[1]
    kernel, cx = _wrapper(group, dofs)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, dofs, 1) for field in fields]
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        compiler.instruction_counts(tmp_path)
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    for output, width, reference in zip(outputs, (1, dofs), expected, strict=True):
        assert output.shape == (128, group, width, 1) and output.dtype == reference.dtype == np.float32
        actual = output.reshape(-1, width)[:nenv].reshape(reference.shape)
        np.testing.assert_array_equal(actual, reference)
