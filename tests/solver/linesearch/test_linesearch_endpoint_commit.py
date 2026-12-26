from pathlib import Path

import numpy as np
import pytest

from tests.scenarios.test_linesearch_frozen_interval import run_trace


def _wrapper(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import linesearch_endpoint_commit as _linesearch_endpoint_commit

    cx = _conv.Context(group)
    active = cx.temp(1, 1, nl.int32)
    points = [cx.temp(1, 4) for _ in range(4)]
    lo, hi = _linesearch_endpoint_commit.emit(cx, active, *points)
    assert cx.peak == cx.live == 100 * group <= _conv.CAPACITY
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = lo.slot, hi.slot

    @nki.jit
    def kernel(active, lo, hi, next_lo, next_hi):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((active, lo, hi, next_lo, next_hi)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in destinations]
        for index, slot in enumerate(destinations):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs[0], outputs[1]

    return kernel


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,late_first,split', [(1, True, False), (7, False, True), (129, True, True),
                                                   (7, True, False)])
def test_commits(backend, nenv, late_first, split, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing

    targets = (0.8125, 1.984375) if late_first else (1.984375, 0.8125)
    mixed, _ = run_trace(targets, np.float32)
    solos = [run_trace([target], np.float32)[0] for target in targets]
    group = (nenv + 127) // 128
    lanes = np.zeros(128 * group, dtype=int)
    lanes[:nenv] = np.arange(nenv) % 2
    shape = (128, group, 1, 4)
    kernel = _wrapper(group)
    old = [point[lanes].reshape(shape) for point in mixed[0][1:]]
    for round_index in (1, 2):
        active = ~mixed[round_index - 1][0]
        rounds = (round_index, round_index)
        if split:
            active = ~mixed[1][0]
            rounds = (1, 0) if round_index == 1 else (1, 2)
        candidates, expected = [], []
        for side, source_round in enumerate(rounds, start=1):
            candidate = mixed[source_round][side].copy()
            reference = np.stack([solo[0 if split and solo[1][0].item() else source_round][side][0]
                                  for solo in solos])
            candidate[~active] = reference[~active] + 32
            candidates.append(candidate[lanes].reshape(shape))
            expected.append(reference[lanes].reshape(shape))
        mask = active[lanes].astype(np.int32).reshape(128, group, 1, 1)
        if backend == 'nki':
            with _testing.simulator_only():
                old = nki.simulate(kernel)(mask, *old, *candidates)
        else:
            from tests.support.compiled import compile_trn2

            neff, old = compile_trn2(kernel, mask, *old, *candidates, artifacts_dir=str(tmp_path / str(round_index)),
                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        for actual, reference in zip(old, expected, strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True)
