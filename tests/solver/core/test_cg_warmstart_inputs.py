# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Warmstart selection ported from mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import DisableBit


def cg_warmstart_inputs(dtype, *, disable_warmstart=False):
    """Return (CG model, batched data, expected qacc), without running CG."""
    mjm = testing.model('boxstack')
    source, = testing.staged(mjm, testing.states(mjm, 1), 'mj_forward')
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    if disable_warmstart:
        mjm.opt.disableflags |= int(DisableBit.WARMSTART)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source, source], model, dtype)
    smooth = data.qacc_smooth
    optimum = data.qacc[0]
    warm = np.stack((optimum, smooth[1] - (optimum - smooth[1])))
    data = data.replace(qacc_warmstart=warm, qacc=smooth.copy())
    warm_cost = init_context(model, data, warm).cost
    smooth_cost = init_context(model, data, smooth).cost
    rows = '\n'.join(f'row {row}: warm={wc}, smooth={sc}'
                     for row, (wc, sc) in enumerate(zip(warm_cost, smooth_cost, strict=True)))
    assert warm_cost.dtype == smooth_cost.dtype == dtype, rows
    assert np.all(np.any(warm != smooth, axis=1)), rows
    assert warm_cost[0] < smooth_cost[0] and smooth_cost[1] < warm_cost[1], rows
    expected = smooth.copy()
    if not model.opt.disableflags & DisableBit.WARMSTART:
        use_warm = warm_cost < smooth_cost
        expected[use_warm] = warm[use_warm]
    return model, data, expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('disabled', [False, True], ids=['enabled', 'disabled'])
def test_cg_warmstart_inputs(dtype, disabled):
    model, data, expected = cg_warmstart_inputs(dtype, disable_warmstart=disabled)
    smooth, warm = data.qacc_smooth, data.qacc_warmstart
    want = np.stack((smooth[0] if disabled else warm[0], smooth[1]))

    def check(actual, reference):
        testing.assert_fields({'qacc': actual}, {'qacc': reference}, 'solve_cg@training', 'boxstack', dtype)

    try:
        check(expected, want)
        if not disabled:
            for wrong in (smooth, warm):
                with pytest.raises(AssertionError, match='qacc:'):
                    check(wrong, expected)
    except (AssertionError, pytest.fail.Exception) as error:
        for row, costs in enumerate(zip(init_context(model, data, warm).cost,
                                        init_context(model, data, smooth).cost, strict=True)):
            error.add_note(f'row {row}: warm={costs[0]}, smooth={costs[1]}')
        raise
