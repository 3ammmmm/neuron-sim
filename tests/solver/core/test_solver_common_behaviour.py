# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
"""Check the CG starting vector before the second contact solve, not its iterates."""
# Warmstart selection ported from mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.cases import CASES, rebuild


@pytest.fixture(params=[case for case in CASES if case.solver == mujoco.mjtSolver.mjSOL_CG],
                ids=lambda recipe: recipe.label())
def snapshot(request):
    recipe = request.param
    mjm, source = rebuild(recipe)
    mujoco.mj_step(mjm, source)
    mujoco.mj_step1(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    assert not source.warning.number.any()
    assert source.nefc and (source.contact.efc_address >= 0).any()
    return mjm, source, Path(recipe.xml).stem


def _cost(mjm, source, candidate):
    scratch = copy.copy(source)
    residual = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, scratch, residual, candidate)
    row_cost = np.empty(1)
    mujoco.mj_constraintUpdate(mjm, scratch, residual - source.efc_aref, row_cost)
    delta = candidate - source.qacc_smooth
    mass_delta = np.empty(mjm.nv)
    mujoco.mj_mulM(mjm, scratch, mass_delta, delta)
    return row_cost[0] + 0.5 * (delta @ mass_delta)


def _check_start(snapshot, dtype, *, paired):
    mjm, source, name = snapshot
    model = loader.put_model(mjm).cast(dtype)
    warm = source.qacc_warmstart[None, :]
    smooth = source.qacc_smooth
    if paired:
        warm = np.vstack((warm, smooth - (warm - smooth)))
    data = loader.put_data(mjm, [source] * len(warm), model, dtype)
    if paired:
        data = data.replace(qacc_warmstart=warm.astype(dtype))

    warm_cost = np.array([_cost(mjm, source, candidate) for candidate in warm])
    smooth_cost = _cost(mjm, source, smooth)
    assert np.isfinite(warm_cost).all() and np.isfinite(smooth_cost)
    if paired:
        assert warm_cost.min() < smooth_cost < warm_cost.max(), (warm_cost, smooth_cost)
    expected = np.where((warm_cost <= smooth_cost)[:, None], warm, smooth)

    warm_ctx, smooth_ctx = (init_context(model, data, candidate)
                            for candidate in (data.qacc_warmstart, data.qacc_smooth))
    assert np.isfinite(warm_ctx.cost).all() and np.isfinite(smooth_ctx.cost).all()
    selected = np.where((warm_ctx.cost <= smooth_ctx.cost)[:, None], warm_ctx.qacc, smooth_ctx.qacc)

    def check(actual):
        testing.assert_fields({'qacc': actual}, {'qacc': expected}, 'solve_cg@training', name, dtype)

    check(selected)
    if paired:
        for wrong in (data.qacc_warmstart, data.qacc_smooth):
            with pytest.raises(AssertionError, match='qacc:'):
                check(wrong)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_original_second_step(snapshot, dtype):
    _check_start(snapshot, dtype, paired=False)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_paired_warmstart_perturbation(snapshot, dtype):
    _check_start(snapshot, dtype, paired=True)
