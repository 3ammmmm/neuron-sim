"""CG exit flag and counter of the kernel against MuJoCo exits and a shared iteration limit, simulated and compiled.
"""

import numpy as np
import pytest

from neuron_sim.runtime import flags
from tests.constraint.core.test_efc_jac import compile_program
from tests.runtime.test_cg_exit_flags_fixture import assert_cg_exit_diagnostics, build_cg_exit_case


def run(model, mode, fields, backend, tmp_path):
    import nki

    from neuron_sim.solver.cg import cg_exit_diagnostics as diagnostics
    from tests.support import kernel_contract_checks as _testing

    size = len(fields[0])
    group = (size + 127) // 128
    kernel = diagnostics.build(model, group, mode=mode)
    args = []
    for field, shape in zip(fields, kernel.shapes, strict=True):
        packed = np.full(shape, -1, dtype=np.int32)
        packed.reshape(128 * group, -1)[:size] = field.reshape(size, -1)
        args.append(packed)
    if backend == 'sim':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    return tuple(value.reshape(128 * group, *source.shape[1:])[:size]
                 for value, source in zip(outputs, fields[:2], strict=True))


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode', ['training', 'validation'])
def test_c_witnesses(mode, backend, tmp_path):
    case = build_cg_exit_case(mode, np.float32)
    converged = np.array([w.meets_tolerance(case.model.opt.tolerance) for w in case.witnesses])
    niter = np.array([w.niter for w in case.witnesses])
    words, counts = run(case.model, mode, (case.data.flags, case.data.overflow_count, converged, niter),
                        backend, tmp_path)
    assert_cg_exit_diagnostics(case, case.data.replace(flags=words, overflow_count=counts))


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,size', [('training', 129), ('validation', 129), ('validation', 1)])
def test_exit_at_same_limit(mode, size, backend, tmp_path):
    case = build_cg_exit_case('training', np.float32)
    cap = case.model.opt.iterations
    rows = np.arange(size)
    limit = rows % 4 != 2
    converged = rows % 4 == 1
    niter = np.where(limit, cap, cap - 1)
    mask = 1 << flags.bit('SOLVER_NOT_CONVERGED')
    words = np.full(size, (1 << 30) | 1, dtype=np.int32)
    words[rows % 4 == 3] |= mask
    counts = (np.arange(size * case.old_counts.shape[1], dtype=np.int32).reshape(size, -1) + 2**25 + 1)
    expected_words, expected_counts = words.copy(), counts.copy()
    if mode == 'validation':
        failed = (rows % 4 == 0) | (rows % 4 == 3)
        expected_words[failed] |= mask
        expected_counts[failed, flags.counter_index('solver_not_converged')] += 1
    actual = run(case.model, mode, (words, counts, converged, niter), backend, tmp_path)
    np.testing.assert_array_equal(actual[0], expected_words, strict=True)
    np.testing.assert_array_equal(actual[1], expected_counts, strict=True)
