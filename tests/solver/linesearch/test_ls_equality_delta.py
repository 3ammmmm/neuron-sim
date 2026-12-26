from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta


def _wrapper(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import ls_equality_delta as _ls_equality_delta

    cx = _conv.Context(group)
    inputs = [cx.temp(1, 1) for _ in range(4)]
    result = _ls_equality_delta.emit(cx, *inputs)
    assert cx.instructions['DMA'] == 0
    assert cx.live == 5 * group * 4 and cx.peak <= _conv.CAPACITY
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(Jaref, Jv, efc_D, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((Jaref, Jv, efc_D, alpha)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        delta = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=delta, src=slots[dest])
        return delta

    return kernel, cx.peak


def _check(rows, expected, group, folder=None):
    import nki

    from tests.support import kernel_contract_checks as _testing

    fields = np.asarray(rows, dtype=np.float32).T
    expected = np.asarray(expected, dtype=np.float32)
    np.testing.assert_array_equal(equality_search_delta(*fields), expected, strict=True)
    shape = (128, group, 1, 1)
    args = [np.pad(field, (0, 128 * group - field.size)).reshape(shape) for field in fields]
    kernel, peak = _wrapper(group)
    if folder is None:
        with _testing.simulator_only():
            actual = nki.simulate(kernel)(*args)
    else:
        from tests.support import compiled

        compiler = compiled.fresh()
        neff, actual = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert actual.shape == shape
    np.testing.assert_array_equal(actual.ravel(), np.pad(expected, (0, actual.size - expected.size)), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('row,expected', [
    ((2, -2, 3, .5), -4.5), ((-2, -2, 3, .5), 7.5), ((0, -2, 3, .5), 1.5),
    ((2, -2, 3, 0), 0), ((2, -2, 1, .5), -1.5), ((2, -2, 3, 2), 0),
    ((1, 1, 1, 2**-25), 2**-25),
], ids=['descent', 'reversed-start', 'zero-start', 'zero-step', 'weight', 'crossing', 'tiny-step'])
def test_single_row(row, expected):
    _check([row], [expected], 1)


@pytest.mark.parametrize('nenv,group', [(7, 1), (129, 2)])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_mixed(nenv, group, compiled, tmp_path):
    rng = np.random.default_rng(169)
    start, rate = rng.integers(-8, 9, (2, nenv)).astype(np.float32)
    weight = rng.integers(1, 9, nenv).astype(np.float32)
    step = rng.integers(-8, 9, nenv).astype(np.float32) / 4
    start[:2], rate[:2], weight[:2], step[:2] = (2, -1), (-2, 4), (3, 2), (.5, -.25)
    end = start + step * rate
    delta = .5 * weight * (end**2 - start**2)
    np.testing.assert_array_equal(delta[:2], [-4.5, 3])
    _check(np.column_stack((start, rate, weight, step)), delta, group, tmp_path if compiled else None)
