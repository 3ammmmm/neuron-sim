"""Compare persistent friction and independently active limits with same-frame C rows."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction

XML = '''<mujoco>
  <option jacobian="dense"/>
  <worldbody><body>
    <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
    <joint name="drive" type="slide" axis="1 0 0"/>
    <joint name="stop" type="slide" axis="0 1 0" frictionloss=".25"
           solreffriction="-20 -8" solimpfriction=".625 .875 1"
           limited="true" range="-.5 .5" margin=".0625"
           solreflimit="-128 -12" solimplimit=".75 .9375 1"/>
  </body></worldbody>
  <tendon><fixed name="cable" frictionloss=".5"
                 solreffriction="-32 -16" solimpfriction=".5 .75 1"
                 limited="true" range="-1 1" margin=".125"
                 solreflimit="-64 -4" solimplimit=".625 .875 1">
    <joint joint="drive" coef="-2"/>
  </fixed></tendon>
</mujoco>'''
CASES = ((False, False), (True, False), (False, True), (True, True))
FIELDS = ('efc_type', 'efc_id', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def assembly(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = []
    for joint, tendon in CASES:
        state = mujoco.MjData(mjm)
        state.qpos[:] = (-.75 if tendon else .125, .625 if joint else .25)
        state.qvel[:] = (.375, -.25)
        sources.append(state)

    model = loader.put_model(mjm).cast(dtype)
    prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
    assert all(state.ncon == state.nefc == 0 for state in prepared)
    data = loader.put_data(mjm, prepared, model, dtype)
    assert not data.efc_active.any()
    references = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    with (patch.object(constraint_friction, 'run', wraps=constraint_friction.run) as friction,
          patch.object(constraint_assemble, 'finish', wraps=constraint_assemble.finish) as finish):
        result = run_segment(model, data, 'constraint_assemble', device='reference')
    friction.assert_called_once()
    finish.assert_called_once()
    assert result.dtype == dtype
    return references, finish.call_args.args[1], result


@pytest.mark.parametrize('env', range(len(CASES)), ids=['neither', 'joint', 'tendon', 'both'])
def test_shared_finish(assembly, env):
    references, rows, result = assembly
    reference = references[env]
    joint, tendon = CASES[env]
    active = [True, True, False, joint, False, tendon]
    np.testing.assert_array_equal(rows.efc_active[env], active)
    np.testing.assert_array_equal(result.efc_active[env], active)

    kinds = mujoco.mjtConstraint
    segments = {(kinds.mjCNSTR_FRICTION_DOF, 1): 'constraint_friction',
                (kinds.mjCNSTR_FRICTION_TENDON, 0): 'constraint_friction'}
    if joint:
        segments[kinds.mjCNSTR_LIMIT_JOINT, 1] = 'constraint_limit_joint'
    if tendon:
        segments[kinds.mjCNSTR_LIMIT_TENDON, 0] = 'constraint_limit_tendon'
    c_keys = list(zip(reference.efc_type, reference.efc_id, strict=True))
    assert len(c_keys) == len(segments) and set(c_keys) == segments.keys()
    indices = [c_keys.index(key) for key in segments]
    want = {name: getattr(reference, name)[indices] for name in (*FIELDS, 'efc_vel') if name != 'efc_J'}
    want['efc_J'] = reference.efc_J.reshape(reference.nefc, -1)[indices]
    got = {name: getattr(result, name)[env, active] for name in FIELDS}
    got['efc_vel'] = rows.efc_J[env, active] @ rows.qvel[env]
    testing.assert_fields(got, want, 'constraint_assemble', 'constraints', result.dtype)
    for fields in (want, got):
        assert np.all(fields['efc_vel'] != 0)
        assert np.all(fields['efc_D'] > 0)
        assert np.all(fields['efc_aref'] != 0)
    for slot, index, segment in zip(np.flatnonzero(active), indices, segments.values(), strict=True):
        testing.assert_fields({'efc_pos_imp': rows.efc_pos_imp[env, slot]},
                              {'efc_pos_imp': reference.efc_pos[index] - reference.efc_margin[index]},
                              segment, 'constraints', result.dtype)
