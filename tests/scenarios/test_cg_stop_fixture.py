import copy
from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing

CAP = 14
DISABLED = mujoco.mjtDisableBit.mjDSBL_ISLAND | mujoco.mjtDisableBit.mjDSBL_WARMSTART
OUTPUTS = ('qacc', 'qfrc_constraint', 'efc_force', 'efc_state')


@dataclass
class Batch:
    model: mujoco.MjModel
    inputs: list[mujoco.MjData]
    outputs: list[mujoco.MjData]


def build(order=(0, 1)):
    model = testing.model('constraints')
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.disableflags |= DISABLED
    model.opt.tolerance = 1e-4
    model.opt.iterations = CAP
    sources = testing.states(model, 2, seed=0)
    inputs = testing.staged(model, [sources[index] for index in order], 'mj_fwdPosition',
                            'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    return Batch(model, inputs, testing.staged(model, inputs, 'mj_fwdConstraint'))


@pytest.fixture
def batch():
    return build()


def assert_outputs_equal(actual, expected):
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)


def test_stop_counts(batch):
    early, capped = batch.outputs
    assert 0 < early.solver_niter[0] < batch.model.opt.iterations
    assert capped.solver_niter[0] == batch.model.opt.iterations
    for start, result in zip(batch.inputs, batch.outputs, strict=True):
        assert start.nisland == 0 and start.nefc > 0
        assert np.any(result.efc_force != 0)
        assert not np.array_equal(result.qacc, start.qacc_smooth)
        for name in OUTPUTS:
            assert np.isfinite(getattr(result, name)).all(), name


@pytest.mark.parametrize('index', [pytest.param(0, id='early'), pytest.param(1, id='capped')])
def test_increase_cap(batch, index):
    model = copy.copy(batch.model)
    model.opt.iterations += 10
    extended, = testing.staged(model, [batch.inputs[index]], 'mj_fwdConstraint')
    original = batch.outputs[index]
    if index == 0:
        assert extended.solver_niter[0] == original.solver_niter[0]
        assert_outputs_equal(extended, original)
    else:
        assert extended.solver_niter[0] > batch.model.opt.iterations
        assert not np.array_equal(extended.qacc, original.qacc)


def test_rebuild_reversed(batch):
    reverse = build((1, 0))
    for index, other in enumerate((1, 0)):
        for name in ('qpos', 'qvel', 'qacc_smooth', 'efc_J', 'efc_aref'):
            np.testing.assert_array_equal(getattr(reverse.inputs[index], name), getattr(batch.inputs[other], name))
        assert reverse.outputs[index].solver_niter[0] == batch.outputs[other].solver_niter[0]
        assert_outputs_equal(reverse.outputs[index], batch.outputs[other])
