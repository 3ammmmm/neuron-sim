# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 engine_core_constraint.c: compare mixed-row updates at the selected point."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature
from tests.solver.linesearch.test_newton_linesearch_budget import observe


def constraint_at(mjm, source, qacc):
    jar = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, jar, qacc.astype(np.float64))
    jar -= source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, jar, None)
    return jar, source.efc_state.copy(), source.efc_force.copy()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('start,target,crossed', [(4, -3, 1), (4, 18, 0), (28, 15, 0)],
                         ids=['limit-release', 'friction-exit', 'friction-enter'])
def test_mixed_curvature(dtype, start, target, crossed, monkeypatch):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" gravity="0 0 0" ls_iterations="4"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint type="slide"/><geom/><body><geom/>
        <joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"
               frictionloss="24" solimpfriction=".75 .75 .001"/>
      </body></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    mujoco.mj_forward(mjm, source)
    kinds = mujoco.mjtConstraint
    np.testing.assert_array_equal(source.efc_type, [kinds.mjCNSTR_FRICTION_DOF, kinds.mjCNSTR_LIMIT_JOINT])
    jac = source.efc_J.reshape(2, mjm.nv)
    np.testing.assert_array_equal(jac, [[0, 1], [0, -1]])
    optimum = np.array([0., target])
    _, _, force = constraint_at(mjm, source, optimum)
    mujoco.mj_mulM(mjm, source, source.qfrc_applied, optimum)
    source.qfrc_applied[:] -= jac.T @ force
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    slots = np.flatnonzero(data.efc_active[0])
    np.testing.assert_array_equal(data.efc_type[0, slots], source.efc_type)
    friction, limit = slots
    qacc = np.array([[0, start]], dtype=dtype)
    search = np.array([[0, np.sign(target - start)]], dtype=dtype)
    ctx = replace(init_context(model, data, qacc), search=search)
    trace, selected, _ = observe((model, data, ctx), monkeypatch)
    last = trace[1][2] / 2
    assert selected != last and selected in [alpha for _, _, alpha in trace]
    accepted, alpha, _ = linesearch_result(model, data, ctx)
    np.testing.assert_array_equal(alpha, [selected])
    endpoint = (qacc + selected * search)[0]
    np.testing.assert_array_equal(accepted.qacc[0], endpoint)
    assert_fields({'qacc': endpoint}, {'qacc': optimum}, 'solve_newton@training', dtype=dtype)
    jar, states, _ = constraint_at(mjm, source, endpoint)
    for other in (qacc[0], (qacc + last * search)[0]):
        _, other_states, _ = constraint_at(mjm, source, other)
        np.testing.assert_array_equal(np.flatnonzero(states != other_states), [crossed])
    np.testing.assert_array_equal(accepted.Jaref[0, slots], jar)
    np.testing.assert_array_equal(accepted.active[0, slots], states == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)

    limit_only = accepted.active & (np.arange(data.efc_D.shape[1]) == limit)
    limit_block = _curvature(model, data.replace(M=np.zeros_like(data.M)), replace(accepted, active=limit_only))
    friction_block = friction_curvature(data.efc_J[:, friction], data.efc_D[:, friction],
                                        data.efc_frictionloss[:, friction], accepted.Jaref[:, friction])
    hessian = mass_base(model, data) + limit_block + friction_block
    for axis in np.eye(mjm.nv, dtype=dtype):
        _, before_state, before = constraint_at(mjm, source, endpoint - axis / 2)
        _, after_state, after = constraint_at(mjm, source, endpoint + axis / 2)
        np.testing.assert_array_equal(before_state, states)
        np.testing.assert_array_equal(after_state, states)
        friction_delta, limit_delta = (after - before)[:, None] * jac
        inertia = np.empty(mjm.nv)
        mujoco.mj_mulM(mjm, source, inertia, axis.astype(np.float64))
        assert_fields({'qfrc_constraint': -friction_block[0] @ axis}, {'qfrc_constraint': friction_delta},
                      'solve_newton@training', dtype=dtype)
        assert_fields({'qfrc_smooth': limit_block[0] @ axis}, {'qfrc_smooth': -limit_delta},
                      'acceleration', dtype=dtype)
        assert_fields({'qfrc_smooth': hessian[0] @ axis}, {'qfrc_smooth': inertia - friction_delta - limit_delta},
                      'acceleration', dtype=dtype)
