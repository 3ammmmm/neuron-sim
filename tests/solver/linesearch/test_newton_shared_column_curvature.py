from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch
from neuron_sim.primitives.support.reference import full_m


def shared_column_inputs(position, applied_force=0.):
    """Return a fresh (MjModel, MjData) staged immediately before mj_fwdConstraint."""
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="Newton" iterations="1" jacobian="dense" gravity="0 0 0">
        <flag warmstart="disable"/>
      </option>
      <worldbody><body name="slider">
        <joint type="slide" axis="1 0 0" range="-.1 .1"/>
        <joint type="slide" axis="0 1 0"/>
        <geom size=".05" mass="1"/>
      </body></worldbody>
      <equality><connect body1="slider" anchor="0 0 0" solref=".06 1"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[:] = [position, .07]
    source.qfrc_applied[0] = applied_force
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    source.qacc[:] = source.qacc_smooth
    return mjm, source


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('position,force,limit_active,crosses', [
    pytest.param(.18, 0., True, False, id='quadratic'),
    pytest.param(.18, -400., False, True, id='satisfied'),
    pytest.param(-.101, 0., True, True, id='release'),
])
def test_shared_column_step(position, force, limit_active, crosses, dtype):
    mjm, source = shared_column_inputs(position, force)
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    residual = jac @ source.qacc_smooth - source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    equality = source.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    limit = source.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    active = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    assert equality.sum() == 3 and limit.sum() == 1 and source.nefc == 4
    assert active[equality].all() and active[limit].item() == limit_active
    shared = jac[equality].any(axis=0) & jac[limit].any(axis=0)
    assert shared.any()

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    mass = full_m(model, data)[0]
    def curvature(family):
        rows = family & active
        block = jac[rows].astype(dtype)
        return block.T @ (source.efc_D[rows, None].astype(dtype) * block)

    eq_curve, limit_curve = curvature(equality), curvature(limit)
    assert (eq_curve.diagonal()[shared] > 0).all()
    if limit_active:
        assert (limit_curve.diagonal()[shared] > 0).all()
    else:
        assert not limit_curve.any()
    constraint_curve = eq_curve.copy()
    constraint_curve += limit_curve

    start = data.qacc_smooth
    gradient = mass @ start[0] - data.qfrc_smooth[0] - jac.T.astype(dtype) @ source.efc_force.astype(dtype)
    direction = np.linalg.solve(mass + constraint_curve, -gradient)[None, :]
    ctx = replace(init_context(model, data, start), search=direction)
    step = linesearch(model, data, ctx)

    mujoco.mj_fwdConstraint(mjm, source)
    assert source.solver_niter.sum() == 1
    testing.assert_fields({'qacc': step.qacc}, {'qacc': source.qacc[None, :]}, 'solve_newton@training', dtype=dtype)
    final_active = (jac[limit] @ step.qacc[0] - source.efc_aref[limit]).item() < 0
    assert (final_active != limit_active) == crosses
