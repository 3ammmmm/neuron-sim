"""Retained CG row force of the kernel against the reference forces and MuJoCo records, simulated and compiled.
"""

from pathlib import Path

import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_cg_zero_step_row_force import MODEL, build


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_commit(nenv, compiled, tmp_path):
    import nki

    from neuron_sim.solver.cg import cg_commit_row_force as commit
    from tests.support import kernel_contract_checks as _testing

    model, data, current, candidate = build(np.float32)
    points = (current, candidate)
    forces = np.concatenate([init_context(model, data, point.qacc.astype(np.float32)).efc_force for point in points])
    records = np.concatenate([point.efc_force for point in points])
    group = (nenv + 127) // 128
    lane = np.arange(nenv)
    start = (lane // 2) % 2
    moved = lane % 3 != 0
    selected = np.where(moved, 1 - start, start)

    def pack(values):
        padded = np.concatenate((values, np.repeat(values[:1], 128 * group - nenv, axis=0)))
        return padded.reshape(128, group, -1, 1)

    inputs = (pack(moved.astype(np.float32)), pack(forces[start]), pack(forces[1 - start]))
    kernel = commit.build(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, output = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*inputs)

    assert output.shape == inputs[1].shape
    actual = output.reshape(-1, forces.shape[1])[:nenv]
    testing.assert_fields({'efc_force': actual}, {'efc_force': records[selected]}, 'solve_cg@training', MODEL,
                          np.float32)
    np.testing.assert_array_equal(actual, forces[selected], strict=True)
