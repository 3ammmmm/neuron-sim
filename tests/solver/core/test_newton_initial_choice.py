# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Pre-iteration fixture based on MuJoCo 4.1.0 engine_forward.c: warmstart."""

import copy
from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context


@dataclass(frozen=True)
class ChoiceWitness:
    cost_warmstart: np.ndarray
    cost_smooth: np.ndarray
    use_warmstart: np.ndarray
    qacc: np.ndarray


def _candidate_cost(mjm, source, qacc):
    jar = np.empty(source.nefc)
    cost = np.empty(1)
    mujoco.mj_mulJacVec(mjm, source, jar, qacc)
    mujoco.mj_constraintUpdate(mjm, source, jar - source.efc_aref, cost)
    delta = qacc - source.qacc_smooth
    product = np.empty_like(delta)
    mujoco.mj_mulM(mjm, source, product, delta)
    return cost.item() + 0.5 * (delta @ product)


def rebuild_newton_initial_choice(dtype=np.float64, *, swapped=False):
    """Return (model, pre-constraint batched data, independent zero-iteration C witness)."""
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
        <option solver="Newton" iterations="0" gravity="0 0 0"><flag island="disable"/></option>
        <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <equality><joint joint1="slide" solimp=".5 .5 .001"/></equality></mujoco>''')
    warmstarts = (0.6, -1.0)
    sources, starts, warm_costs, smooth_costs, choices = [], [], [], [], []
    for applied, warm in zip((2.0, 2.5), warmstarts[::-1] if swapped else warmstarts, strict=True):
        source = mujoco.MjData(mjm)
        source.qfrc_applied[:] = applied
        source.qacc_warmstart[:] = warm
        for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
            stage(mjm, source)
        assert source.nefc == 1
        sources.append(source)
        probe = copy.copy(source)
        mujoco.mj_fwdConstraint(mjm, probe)
        assert not probe.solver_niter.any()
        use_warm = np.array_equal(probe.qacc, source.qacc_warmstart)
        assert use_warm != np.array_equal(probe.qacc, source.qacc_smooth)
        choices.append(use_warm)
        starts.append(probe.qacc.copy())
        warm_costs.append(_candidate_cost(mjm, copy.copy(source), source.qacc_warmstart))
        smooth_costs.append(_candidate_cost(mjm, copy.copy(source), source.qacc_smooth))

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    return model, data, ChoiceWitness(np.array(warm_costs), np.array(smooth_costs), np.array(choices), np.stack(starts))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('swapped', [False, True], ids=['original', 'swapped'])
def test_newton_initial_choice(dtype, swapped):
    model, data, witness = rebuild_newton_initial_choice(dtype, swapped=swapped)
    np.testing.assert_array_equal(witness.use_warmstart, [not swapped, swapped])
    assert np.all(witness.cost_warmstart != witness.cost_smooth)
    np.testing.assert_array_equal(witness.cost_warmstart < witness.cost_smooth, witness.use_warmstart)

    warm = init_context(model, data, data.qacc_warmstart)
    smooth = init_context(model, data, data.qacc_smooth)
    for ctx, reference in ((warm, witness.cost_warmstart), (smooth, witness.cost_smooth)):
        testing.assert_fields({'solver_cost': ctx.cost}, {'solver_cost': reference},
                              'solve_newton@training', dtype=dtype)
    assert np.all(warm.cost != smooth.cost)
    use_warm = warm.cost <= smooth.cost
    start = np.where(use_warm[:, None], warm.qacc, smooth.qacc)
    testing.assert_fields({'use_warmstart': use_warm, 'qacc': start},
                          {'use_warmstart': witness.use_warmstart, 'qacc': witness.qacc},
                          'solve_newton@training', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swap_preserves_environment(dtype):
    _, original, before = rebuild_newton_initial_choice(dtype)
    _, swapped, after = rebuild_newton_initial_choice(dtype, swapped=True)
    np.testing.assert_array_equal(swapped.qacc_warmstart, original.qacc_warmstart[::-1])
    for field in ('M', 'qacc_smooth', 'qfrc_smooth', 'qfrc_applied', 'efc_active', 'efc_J', 'efc_D', 'efc_aref'):
        np.testing.assert_array_equal(getattr(swapped, field), getattr(original, field), err_msg=field)
    np.testing.assert_array_equal(after.cost_smooth, before.cost_smooth)
