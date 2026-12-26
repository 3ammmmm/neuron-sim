from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.linesearch_bisection_candidate import bisection_candidate


def _wrapper(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import ls_bisect_candidate as _ls_bisect_candidate

    cx = _conv.Context(group)
    lo, hi = cx.temp(1, 1), cx.temp(1, 1)
    mid = _ls_bisect_candidate.emit(cx, lo, hi)
    assert mid.slot not in (lo.slot, hi.slot)
    assert not cx.free.intersection((lo.slot, hi.slot, mid.slot))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    result = mid.slot
    assert cx.peak <= _conv.CAPACITY

    @nki.jit
    def kernel(left, right):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=left)
        nisa.dma_copy(dst=slots[1], src=right)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return kernel, cx.peak


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_current_endpoints(count, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    intervals = np.array([(2, 9), (3.5, 9), (2, 13), (3.984375, 3.984375), (2.8125, 4.8125)], np.float32)
    index = np.arange(count)
    lo, hi = (intervals[index % len(intervals)] + (index // len(intervals)).astype(np.float32)[:, None]).T
    expected = bisection_candidate(lo, hi)
    group = (count + 127) // 128
    shape = (128, group, 1, 1)
    lanes = np.pad(index, (0, 128 * group - count))
    args = [field[lanes].reshape(shape) for field in (lo, hi)]
    kernel, peak = _wrapper(group)
    if level == 'nki':
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    else:
        from tests.support import compiled

        compiler = compiled.fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    np.testing.assert_array_equal(output, expected[lanes].reshape(shape), strict=True)
