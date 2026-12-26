"""A coupled joint shares a DOF, but not its equality row, with both limits."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.constraint.core.constraint_assemble.reference import finish


def reference_rows(mjm, frame, sides):
    mujoco.mj_forward(mjm, frame)
    shared = mjm.joint('shared').id
    dof = mjm.jnt_dofadr[shared]
    driver = mjm.jnt_dofadr[mjm.joint('driver').id]
    equality = mujoco.mjtConstraint.mjCNSTR_EQUALITY
    limit = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    types = np.array([equality, limit, limit], dtype=np.int32)
    ids = np.array([mjm.equality('pair').id, shared, shared])
    active = np.array([True, 'lower' in sides, 'upper' in sides])
    jac = frame.efc_J.reshape(frame.nefc, mjm.nv)
    assert frame.nefc == active.sum()
    order = []
    for slot in np.flatnonzero(active):
        match = (frame.efc_type == types[slot]) & (frame.efc_id == ids[slot])
        if slot:
            match &= jac[:, dof] == (1 if slot == 1 else -1)
        row, = np.flatnonzero(match)
        order.append(row)
    assert jac[order[0], driver] != 0 and jac[order[0], dof] != 0
    expected = dict(efc_active=active, efc_type=types, efc_id=ids, efc_J=np.zeros((3, mjm.nv)))
    expected['efc_J'][active] = jac[order]
    for name in ('efc_pos', 'efc_margin'):
        expected[name] = np.zeros(3)
        expected[name][active] = getattr(frame, name)[order]
    final = dict(efc_D=frame.efc_D[order], efc_aref=frame.efc_aref[order])
    return expected, final


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('margin, cases', [
    pytest.param(.125, [(0, '')], id='free'),
    pytest.param(.125, [(-.625, 'lower')], id='lower'),
    pytest.param(.125, [(.75, 'upper')], id='upper'),
    pytest.param(.125, [(.5, 'upper'), (0, ''), (-.5, 'lower')], id='mixed'),
    pytest.param(.125, [(-.37501, 'lower'), (-.37499, ''), (.37499, ''), (.37501, 'upper')], id='margin'),
    pytest.param(.75, [(-.125, 'lower upper'), (.125, 'lower upper')], id='overlap'),
])
def test_joint_equality_limit_finish(dtype, margin, cases):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <worldbody>
        <body><joint name="driver" type="slide" ref=".125"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
        <body><joint name="shared" type="slide" range="-.5 .5" margin="{margin}"
                     solreflimit="-96 -8" solimplimit=".625 .875 1"/>
          <inertial pos="0 0 0" mass="4" diaginertia="1 1 1"/></body>
      </worldbody><equality>
        <joint name="pair" joint1="driver" joint2="shared" polycoef=".125 1.5 -.5 .25 0"
               solref="-32 -3" solimp=".375 .75 2"/>
      </equality></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for env, (position, sides) in enumerate(cases):
        frame = mujoco.MjData(mjm)
        frame.qpos[:] = np.array([.3 + env * .125, position], dtype=dtype)
        frame.qvel[:] = np.array([.375, -.25] if sides else [0, 0], dtype=dtype)
        sources.append(frame)
    data = loader.put_data(mjm, sources, model, dtype)
    assert not data.efc_active.any()
    joint = run_segment(model, data, 'constraint_equality_joint', device='reference')
    rows = run_segment(model, joint, 'constraint_limit_joint', device='reference')
    result = finish(model, rows)

    for env, (_, sides) in enumerate(cases):
        expected, final = reference_rows(mjm, sources[env], sides)
        for stage in (rows, result):
            testing.assert_fields({name: getattr(stage, name)[env] for name in expected}, expected,
                                  'constraint_assemble', dtype=dtype)
        active = expected['efc_active']
        testing.assert_fields({name: getattr(result, name)[env, active] for name in final}, final,
                              'constraint_assemble', dtype=dtype)
        np.testing.assert_array_equal(result.efc_aref[env, ~active], 0)
