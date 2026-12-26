"""Compare three constraint families sharing a fixed tendon against MuJoCo C."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

EQUALITY = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(scope='module')
def mjm():
    return mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense"/>
      <worldbody><body>
        <joint name="pull" type="slide" axis="1 0 0"/>
        <joint name="release" type="slide" axis="0 1 0"/>
        <joint name="drive" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body></worldbody>
      <tendon>
        <fixed name="driver"><joint joint="drive" coef="-.5"/></fixed>
        <fixed name="shared" frictionloss=".375" limited="true" range="-1 1" margin=".0625"
               solreffriction="-20 -8" solimpfriction=".5 .75 1" solreflimit="-64 -4" solimplimit=".75 .875 1">
          <joint joint="pull" coef="2"/><joint joint="release" coef="-1"/>
        </fixed>
      </tendon>
      <equality><tendon name="coupling" tendon1="shared" tendon2="driver" polycoef=".25 1 .5 0 0"
                        solref="-32 -2" solimp=".625 .8125 2"/></equality>
    </mujoco>''')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('enabled', [True, False], ids=['coupled', 'uncoupled'])
@pytest.mark.parametrize('side, pull, drive', [('upper', .75, .5), ('lower', -.5, -.5), ('free', .25, .75)])
def test_three_families(mjm, dtype, enabled, side, pull, drive):
    shared = mjm.tendon('shared').id
    coupling = mjm.equality('coupling').id
    sources = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    for source, velocity in zip(sources, [(0, 0, 0), (.375, -.25, .5)], strict=True):
        source.qpos[:] = [pull, .25, drive]
        source.qvel[:] = velocity
        source.eq_active[coupling] = enabled

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    for segment in ('tendon', 'velocity', 'constraint_assemble'):
        data = run_segment(model, data, segment, device='reference')

    expected = {(FRICTION, shared): ('constraint_friction', mjm.tendon_solref_fri, mjm.tendon_solimp_fri)}
    if enabled:
        expected[EQUALITY, coupling] = ('constraint_equality_tendon', mjm.eq_solref, mjm.eq_solimp)
    if side != 'free':
        expected[LIMIT, shared] = ('constraint_limit_tendon', mjm.tendon_solref_lim, mjm.tendon_solimp_lim)

    references = testing.staged(mjm, sources, 'mj_forward')
    for env, reference in enumerate(references):
        jac = np.zeros((mjm.ntendon, mjm.nv))
        mujoco.mju_sparse2dense(jac, reference.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
        testing.assert_fields({'ten_J': data.ten_J[env], 'ten_length': data.ten_length[env]},
                              {'ten_J': jac, 'ten_length': reference.ten_length}, 'tendon', dtype=dtype)
        testing.assert_fields({'ten_velocity': data.ten_velocity[env]}, {'ten_velocity': reference.ten_velocity},
                              'velocity', dtype=dtype)

        keys = list(zip(reference.efc_type, reference.efc_id, strict=True))
        active = np.flatnonzero(data.efc_active[env])
        actual = list(zip(data.efc_type[env, active], data.efc_id[env, active], strict=True))
        assert sorted(keys) == sorted(expected) == sorted(actual)
        slots = active[[actual.index(key) for key in keys]]
        want = {name: getattr(reference, name) for name in (*FIELDS, 'efc_vel')}
        want['efc_J'] = reference.efc_J.reshape(reference.nefc, mjm.nv)
        got = {name: getattr(data, name)[env, slots] for name in FIELDS}
        got['efc_vel'] = got['efc_J'] @ data.qvel[env]
        testing.assert_fields(got, want, 'constraint_assemble', 'constraints', dtype)

        for row, (kind, obj) in enumerate(keys):
            segment, solref, solimp = expected[kind, obj]
            slot = slots[row]
            testing.assert_fields({'efc_solref': data.efc_solref[env, slot], 'efc_solimp': data.efc_solimp[env, slot]},
                                  {'efc_solref': solref[obj], 'efc_solimp': solimp[obj]}, segment, dtype=dtype)
            if kind == EQUALITY:
                assert np.count_nonzero(want['efc_J'][row]) == 3
            else:
                sign = -1 if kind == LIMIT and side == 'upper' else 1
                np.testing.assert_array_equal(want['efc_J'][row], sign * jac[shared])

    assert np.all(references[0].efc_aref != references[1].efc_aref)
