"""Mixed stopping times, with independent MuJoCo Newton references."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing

MODEL = 'quadratic_frictionloss'
FIELDS = ('qacc', 'efc_force', 'solver_niter')


def _validation_model():
    mjm = testing.model(MODEL)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    mjm.opt.iterations = 100
    mjm.opt.tolerance = 1e-8
    return mjm


def make_newton_stop_replay(dtype=np.float64):
    """Return (model, pre-Newton batch, float64 C reference dict); early lane first."""
    mjm = _validation_model()
    airborne, touching = mujoco.MjData(mjm), mujoco.MjData(mjm)
    touching.qpos[2] = 0.011
    inputs = testing.staged(mjm, [airborne, touching], 'mj_fwdPosition', 'mj_fwdVelocity',
                            'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(dtype)
    batch = loader.put_data(mjm, inputs, model, dtype)
    solved = testing.staged(mjm, inputs, 'mj_fwdConstraint')
    assert all(source.nisland == 0 for source in solved)
    reference = loader.put_data(mjm, solved, model)
    early, late = reference.solver_niter
    assert 0 < early < late <= mjm.opt.iterations
    np.testing.assert_array_equal(batch.efc_active.sum(axis=1), [source.nefc for source in solved])
    assert np.any(reference.efc_force[0, batch.efc_active[0]] != 0)
    return model, batch, {name: getattr(reference, name) for name in FIELDS}


def assert_newton_stop_replay(got, reference, dtype=np.float64):
    """Check the two-lane result dict, including the exact per-lane integer counts."""
    testing.assert_fields(got, reference, 'solve_newton@validation', MODEL, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_replay_from_positions(dtype):
    model, batch, reference = make_newton_stop_replay(dtype)
    mjm = _validation_model()
    sources = [mujoco.MjData(mjm) for _ in batch.qpos]
    for source, qpos in zip(sources, batch.qpos, strict=True):
        source.qpos[:] = qpos
        mujoco.mj_forward(mjm, source)
    replay = loader.put_data(mjm, sources, model, dtype)
    np.testing.assert_array_equal(batch.solver_niter, 0)
    assert_newton_stop_replay({name: getattr(replay, name) for name in FIELDS}, reference, dtype)


@pytest.mark.parametrize('field', FIELDS)
def test_reject_changed_early_lane(field):
    _, batch, reference = make_newton_stop_replay()
    got = {**reference, field: reference[field].copy()}
    if field == 'solver_niter':
        got[field][:] = reference[field][1]
    elif field == 'efc_force':
        row = np.flatnonzero(batch.efc_active[0] & (reference[field][0] != 0))[0]
        got[field][0, row] = 0
    else:
        got[field][0] = reference[field][1]
    with pytest.raises(AssertionError, match=field):
        assert_newton_stop_replay(got, reference)
