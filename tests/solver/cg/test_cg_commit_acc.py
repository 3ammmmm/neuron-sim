import copy
from pathlib import Path

import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.scenarios.test_cg_stop_fixture import build


def _wrapper(nv, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_commit_acc as _cg_commit_acc
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    active = cx.temp(1, 1, nl.int32)
    old, candidate = cx.temp(nv, 1), cx.temp(nv, 1)
    result = _cg_commit_acc.emit(cx, active, old, candidate)
    assert cx.peak == cx.live == 4 * group * (1 + 3 * nv)
    assert cx.instructions['DMA'] == 0
    shapes, dtypes, ops, dst = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(active, old, candidate):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((active, old, candidate)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel


def _solution(batch, cap):
    model = copy.copy(batch.model)
    model.opt.iterations = cap
    states = testing.staged(model, batch.inputs, 'mj_fwdConstraint')
    return np.stack([state.qacc for state in states])


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,at_stop', [(2, True), (129, False), (1, True)])
def test_two_rounds(compiled, nenv, at_stop, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    batch = build()
    counts = np.array([state.solver_niter[0] for state in batch.outputs])
    assert 1 < counts[0] < counts[1] == batch.model.opt.iterations
    first = counts[0] if at_stop else counts[1] - 1
    group = (nenv + 127) // 128
    nv = batch.model.nv
    kernel = _wrapper(nv, group)
    lanes = np.arange(128 * group) % nenv % 2
    shape = (128, group, nv, 1)
    old = _solution(batch, first - 1)[lanes].astype(np.float32).reshape(shape)
    if compiled:
        compiler = compiled_support.fresh()
    for iteration in (first, first + 1):
        reference = _solution(batch, iteration)
        for index in np.flatnonzero(counts <= iteration):
            np.testing.assert_array_equal(reference[index], batch.outputs[index].qacc)
        expected = reference[lanes].reshape(shape)
        candidate = expected.astype(np.float32)
        active = (counts[lanes] >= iteration).astype(np.int32).reshape(128, group, 1, 1)
        candidate += (1 - active) * 32
        if active.any():
            assert np.any((candidate != old) & (active != 0))
        if compiled:
            folder = tmp_path / str(iteration)
            neff, actual = compiler.compile_trn2(kernel, active, old, candidate, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            with _testing.simulator_only():
                actual = nki.simulate(kernel)(active, old, candidate)
        got = {'qacc': actual.reshape(-1, nv)[:nenv]}
        want = reference[lanes[:nenv]]
        testing.assert_fields(got, {'qacc': want}, 'solve_cg@training', 'constraints', np.float32)
        np.testing.assert_array_equal(actual, expected.astype(np.float32), strict=True)
        old = actual
