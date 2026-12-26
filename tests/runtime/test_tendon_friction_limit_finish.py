"""Follow fixed tendon Jacobians into friction and limit rows at two velocities."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(scope='module')
def mjm():
    return mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense"/>
      <worldbody><body>
        <joint name="pull" type="slide" axis="1 0 0"/>
        <joint name="return" type="slide" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body></worldbody><tendon>
        <fixed name="shared" limited="true" range="-1 1" margin=".0625" frictionloss=".375"
               solreffriction="-20 -8" solimpfriction=".6 .8 1" solreflimit="-64 -4" solimplimit=".7 .9 1">
          <joint joint="pull" coef="2"/><joint joint="return" coef="-1"/>
        </fixed>
        <fixed name="other" limited="true" range="-.25 .25" margin=".03125" frictionloss=".875"
               solreffriction="-40 -12" solimpfriction=".5 .7 1" solreflimit="-32 -6" solimplimit=".8 .95 1">
          <joint joint="return" coef="2"/>
        </fixed>
      </tendon></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('side, position', [('upper', .75), ('lower', -.5), ('free', .125), ('margin', .59375)])
def test_tendon_friction_limit_finish(mjm, dtype, side, position):
    sources = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    for source, velocity in zip(sources, [(0, 0), (.375, -.25)], strict=True):
        source.qpos[:] = [position, .25]
        source.qvel[:] = velocity
    model = loader.put_model(mjm).cast(dtype)
    prepared = testing.staged(mjm, sources, 'mj_kinematics', 'mj_comPos')
    data = loader.put_data(mjm, prepared, model, dtype)
    tendons = run_segment(model, data, 'tendon', device='reference')
    result = run_segment(model, tendons, 'constraint_assemble', device='reference')

    shared, other = mjm.tendon('shared').id, mjm.tendon('other').id
    expected = [(FRICTION, shared), (FRICTION, other), (LIMIT, other)]
    if side in ('lower', 'upper'):
        expected.append((LIMIT, shared))
    references = testing.staged(mjm, sources, 'mj_forward')
    for env, reference in enumerate(references):
        jac = np.zeros((mjm.ntendon, mjm.nv))
        mujoco.mju_sparse2dense(jac, reference.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
        testing.assert_fields({'ten_length': tendons.ten_length[env], 'ten_J': tendons.ten_J[env]},
                              {'ten_length': reference.ten_length, 'ten_J': jac}, 'tendon', dtype=dtype)

        keys = list(zip(reference.efc_type, reference.efc_id, strict=True))
        active = np.flatnonzero(result.efc_active[env])
        actual = list(zip(result.efc_type[env, active], result.efc_id[env, active], strict=True))
        assert sorted(keys) == sorted(expected) == sorted(actual)
        slots = active[[actual.index(key) for key in keys]]
        want = {name: getattr(reference, name) for name in FIELDS}
        want['efc_J'] = reference.efc_J.reshape(reference.nefc, mjm.nv)
        for row, (kind, tendon_id) in enumerate(keys):
            upper = kind == LIMIT and (tendon_id == other or side == 'upper')
            np.testing.assert_array_equal(want['efc_J'][row], -jac[tendon_id] if upper else jac[tendon_id])
        got = {name: getattr(result, name)[env, slots] for name in FIELDS}
        testing.assert_fields(got, want, 'constraint_assemble', dtype=dtype)

    assert np.all(references[0].efc_aref != references[1].efc_aref)
