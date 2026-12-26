# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: test the single-row Hessian action.
"""Check the Newton curvature action against same-branch gradient differences."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m, mul_m
from neuron_sim.types import ConstraintType


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def limit_problem(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/>
      <body><joint type="slide" range="-1 1"/><geom size=".1" mass="3"/></body>
      </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    mujoco.mj_fwdPosition(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = constraint_assemble.run(model, loader.put_data(mjm, [source], model, dtype))
    row, = np.flatnonzero(data.efc_active[0])
    assert data.efc_type[0, row] == ConstraintType.LIMIT_JOINT
    np.testing.assert_array_equal(data.efc_J[0, row], [0, -1])
    assert data.efc_D[0, row] > 0
    return model, data, row


def _curvature(model, data, ctx):
    weight = np.where(ctx.active, data.efc_D, 0)
    return full_m(model, data) + data.efc_J.swapaxes(1, 2) @ (weight[..., None] * data.efc_J)


@pytest.mark.parametrize('restoring', [True, False], ids=['restoring', 'zero-force'])
def test_limit_curvature(limit_problem, restoring):
    model, data, row = limit_problem
    sign = -1 if restoring else 1

    def trial(free_acc, distance):
        qacc = np.array([[free_acc, -(data.efc_aref[0, row] + sign * distance)]], dtype=data.dtype)
        ctx = init_context(model, data, qacc)
        assert sign * ctx.Jaref[0, row] >= 1
        assert ctx.active[0, row] == restoring
        if restoring:
            assert ctx.efc_force[0, row] > 0 and ctx.qfrc_constraint[0, 1] < 0
        else:
            np.testing.assert_array_equal(ctx.efc_force, 0)
            np.testing.assert_array_equal(ctx.qfrc_constraint, 0)
        return ctx

    first, second = trial(1, 2), trial(-2, 6)
    delta = second.qacc - first.qacc
    predicted = (_curvature(model, data, first) @ delta[..., None])[..., 0]
    reference = mul_m(model, data, delta) - (second.qfrc_constraint - first.qfrc_constraint)
    assert_fields({'qfrc_smooth': predicted}, {'qfrc_smooth': reference}, 'acceleration', dtype=data.dtype)
