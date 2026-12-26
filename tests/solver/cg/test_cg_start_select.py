"""CG start selection against the reference costs and MuJoCo's start, in float64 and in the kernel.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs

SEGMENT = 'solve_cg@training'
MODEL = 'boxstack'


@pytest.mark.parametrize('tie', [False, True])
def test_float64_c_start(tie):
    model, data, expected = cg_warmstart_inputs(np.float64)
    mjm = testing.model(MODEL)
    source, = testing.staged(mjm, testing.states(mjm, 1), 'mj_forward')
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.opt.iterations = 0
    warm = data.qacc_warmstart.copy()
    if tie:
        warm[:] = data.qacc_smooth
        warm[:, 0] += 1e-16
        assert np.all(warm[:, 0] != data.qacc_smooth[:, 0])
    warm_cost = init_context(model, data, warm).cost
    smooth_cost = init_context(model, data, data.qacc_smooth).cost
    reference = np.where((warm_cost > smooth_cost)[:, None], data.qacc_smooth, warm)
    if tie:
        np.testing.assert_array_equal(warm_cost, smooth_cost)
    else:
        np.testing.assert_array_equal(reference, expected)
    c_start = []
    for candidate in warm:
        source.qacc_warmstart[:] = candidate
        mujoco.mj_fwdConstraint(mjm, source)
        assert not source.solver_niter.any()
        c_start.append(source.qacc.copy())
    testing.assert_fields({'qacc': reference}, {'qacc': np.stack(c_start)}, SEGMENT, MODEL, np.float64)
    np.testing.assert_array_equal(reference, c_start)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,swap,tie', [(2, False, False), (2, True, False), (129, True, False), (1, False, True)])
def test_start(nenv, swap, tie, compiled, tmp_path):
    import nki

    from neuron_sim.solver.cg import cg_start_select as _cg_start_select
    from tests.support import kernel_contract_checks as _testing

    model, data, expected = cg_warmstart_inputs(np.float32)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    warm_cost = init_context(model, data, warm).cost
    smooth_cost = init_context(model, data, smooth).cost
    if tie:
        warm_cost = smooth_cost.copy()
    group = (nenv + 127) // 128
    order = (np.arange(128 * group) + int(swap)) % 2
    kernel = _cg_start_select.build(model, group)
    args = [value[order].reshape(shape) for value, shape in
            zip((warm, smooth, warm_cost, smooth_cost), kernel.shapes, strict=True)]
    if compiled:
        compiler = compiled_support.fresh()
        neff, actual = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)
    assert actual.shape == args[0].shape
    actual = actual.reshape(-1, model.nv)[:nenv]
    reference = expected[order[:nenv]]
    if tie:
        reference = warm[:1] if np.array_equal(actual, warm[:1]) else smooth[:1]
    _testing.assert_kernel_fields(SEGMENT, MODEL, {'qacc': actual}, {'qacc': reference})
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('side', ['warm', 'smooth', 'both'])
def test_nan_cost_takes_smooth(side):
    """A NaN cost on either side picks qacc_smooth, as solve_cg/reference does (warm cost <= smooth cost)."""
    import nki

    from neuron_sim.solver.cg import cg_start_select as _cg_start_select
    from tests.support import kernel_contract_checks as _testing

    model, data, expected = cg_warmstart_inputs(np.float32)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    warm_cost = init_context(model, data, warm).cost.astype(np.float32)
    smooth_cost = init_context(model, data, smooth).cost.astype(np.float32)
    kernel = _cg_start_select.build(model, 1)
    order = np.arange(128) % len(warm)
    bad = 2  # env 0's inputs, where the finite costs pick the warm start
    assert np.array_equal(expected[order[bad]], warm[order[bad]])
    columns = [value[order].copy() for value in (warm, smooth, warm_cost, smooth_cost)]
    if side in ('warm', 'both'):
        columns[2][bad] = np.nan
    if side in ('smooth', 'both'):
        columns[3][bad] = np.nan
    args = [value.reshape(shape) for value, shape in zip(columns, kernel.shapes, strict=True)]
    with _testing.simulator_only():
        actual = nki.simulate(kernel.function)(*args)
    actual = actual.reshape(-1, model.nv)
    np.testing.assert_array_equal(actual[bad], smooth[order[bad]])
    keep = np.ones(128, bool)
    keep[bad] = False
    np.testing.assert_array_equal(actual[keep], expected[order][keep])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_cg_start_select', MODEL) > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity('_cg_start_select', MODEL, group) > 0
