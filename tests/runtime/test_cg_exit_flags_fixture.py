"""Reconstruct pre-CG inputs and check exit diagnostics without running a reference solver."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.types import Data, Model


@dataclass(frozen=True)
class CGWitness:
    nefc: int
    niter: int
    improvement: float
    gradient: float

    def meets_tolerance(self, tolerance):
        return 0 < self.improvement < tolerance or self.gradient < tolerance


@dataclass(frozen=True)
class CGExitCase:
    mode: str
    model: Model
    data: Data
    witnesses: tuple[CGWitness, ...]
    old_flags: np.ndarray
    old_counts: np.ndarray


def build_cg_exit_case(mode, dtype=np.float64):
    """Return packed inputs and independent monolithic C witnesses, in environment order."""
    mjm = testing.model('boxstack')
    mjm.opt.iterations, mjm.opt.tolerance = {'training': (8, 0.), 'validation': (100, 1e-8)}[mode]
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    sources = [testing.states(mjm, 1, seed=seed)[0] for seed in (0, 6, 2)]
    inputs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    witnesses = []
    for source in testing.staged(mjm, inputs, 'mj_fwdConstraint'):
        niter = int(source.solver_niter[0])
        assert source.nefc > 0 and 0 < niter <= mjm.opt.iterations
        improvement = source.solver.improvement[niter - 1]
        gradient = source.solver.gradient[niter - 1]
        assert np.isfinite(improvement) and improvement > 0 and np.isfinite(gradient) and gradient >= 0
        witnesses.append(CGWitness(source.nefc, niter, improvement, gradient))

    for source in inputs:
        source.efc_force[:] = 0
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    bad = 1 << flags.bit('BAD_STATE')
    spd = 1 << flags.bit('SOLVER_NOT_SPD')
    old_flags = np.array([bad, spd, bad | (1 << flags.bit('SOLVER_NOT_CONVERGED'))], dtype=data.flags.dtype)
    old_counts = np.arange(2, 2 + data.overflow_count.size, dtype=data.overflow_count.dtype)
    old_counts = old_counts.reshape(data.overflow_count.shape)
    data = data.replace(flags=old_flags.copy(), overflow_count=old_counts.copy())
    return CGExitCase(mode, model, data, tuple(witnesses), old_flags, old_counts)


def assert_cg_exit_diagnostics(case, result):
    """Compare the complete post-solve diagnostic arrays against the pre-solve snapshots."""
    expected_flags = case.old_flags.copy()
    expected_counts = case.old_counts.copy()
    if case.mode == 'validation':
        for env, witness in enumerate(case.witnesses):
            if not witness.meets_tolerance(case.model.opt.tolerance):
                assert witness.niter == case.model.opt.iterations
                expected_flags[env] |= 1 << flags.bit('SOLVER_NOT_CONVERGED')
                expected_counts[env, flags.counter_index('solver_not_converged')] += 1
    np.testing.assert_array_equal(result.flags, expected_flags, strict=True)
    np.testing.assert_array_equal(result.overflow_count, expected_counts, strict=True)


@pytest.mark.parametrize(('mode', 'iterations', 'tolerance'), [('training', 8, 0.), ('validation', 100, 1e-8)])
def test_c_exit_witnesses(mode, iterations, tolerance):
    case = build_cg_exit_case(mode)
    opt = case.model.opt
    assert (opt.solver, opt.iterations, opt.tolerance) == (mujoco.mjtSolver.mjSOL_CG, iterations, tolerance)
    assert opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    np.testing.assert_array_equal(case.data.efc_active.sum(axis=1), [w.nefc for w in case.witnesses])
    hard = case.witnesses[1]
    assert hard.niter == iterations and hard.gradient > 1e-8 and hard.improvement > 1e-8
    if mode == 'training':
        assert all(w.niter == 8 for w in case.witnesses)
    else:
        assert [w.meets_tolerance(tolerance) for w in case.witnesses] == [True, False, True]


def _record_failure(data, env):
    data.flags[env] |= 1 << flags.bit('SOLVER_NOT_CONVERGED')
    data.overflow_count[env, flags.counter_index('solver_not_converged')] += 1


def test_training_no_new_diagnostic():
    case = build_cg_exit_case('training', np.float32)
    assert_cg_exit_diagnostics(case, case.data)
    _record_failure(case.data, 1)
    with pytest.raises(AssertionError):
        assert_cg_exit_diagnostics(case, case.data)


@pytest.mark.parametrize('fault', ['overwrite', 'whole_batch', 'other_bit', 'other_slot', 'missing_bit'])
def test_validation_exact_delta(fault):
    case = build_cg_exit_case('validation')
    result = case.data
    _record_failure(result, 1)
    assert_cg_exit_diagnostics(case, result)
    column = flags.counter_index('solver_not_converged')
    if fault == 'overwrite':
        result.overflow_count[1, column] = 1
    elif fault == 'whole_batch':
        result.overflow_count[:, column] = case.old_counts[:, column] + 1
    elif fault == 'other_bit':
        result.flags[0] ^= 1 << flags.bit('BAD_STATE')
    elif fault == 'other_slot':
        result.overflow_count[2, (column + 1) % result.overflow_count.shape[1]] += 1
    else:
        result.flags[1] = case.old_flags[1]
    with pytest.raises(AssertionError):
        assert_cg_exit_diagnostics(case, result)
