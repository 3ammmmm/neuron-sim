"""Compare three constraint families sharing one scalar DOF with same-frame C rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

EQUALITY = mujoco.mjtConstraint.mjCNSTR_EQUALITY
FRICTION = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
LIMIT = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(params=['slide', 'hinge'])
def mjm(request):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <compiler angle="radian"/><option jacobian="dense"/>
      <worldbody>
        <body><joint name="driver" type="slide" ref=".125"/>
          <inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/></body>
        <body><joint name="shared" type="{request.param}" range="-.5 .5" margin=".0625"
                     frictionloss=".375" solreffriction="-16 -4" solimpfriction=".5 .75 1"
                     solreflimit="-128 -12" solimplimit=".75 .875 .5"/>
          <inertial pos="0 0 0" mass="4" diaginertia="2 2 2"/></body>
      </worldbody>
      <equality><joint name="pair" joint1="driver" joint2="shared" polycoef=".125 1.5 -.5 .25 0"
                       solref="-48 -6" solimp=".375 .625 2"/></equality>
    </mujoco>''')


def check_frame(mjm, frame, result, env, side, dtype):
    mujoco.mj_forward(mjm, frame)
    joint = mjm.joint('shared').id
    dof = mjm.jnt_dofadr[joint]
    pair = mjm.equality('pair').id
    types = np.array([EQUALITY, FRICTION, LIMIT, LIMIT], dtype=np.int32)
    ids = np.array([pair, dof, joint, joint])
    active = np.array([bool(frame.eq_active[pair]), True, side == 'lower', side == 'upper'])
    np.testing.assert_array_equal(result.efc_active[env], active)
    np.testing.assert_array_equal(result.efc_type[env], types)
    np.testing.assert_array_equal(result.efc_id[env], ids)

    assert frame.nefc == active.sum()
    jac = frame.efc_J.reshape(frame.nefc, mjm.nv)
    rows = []
    for slot in np.flatnonzero(active):
        row, = np.flatnonzero((frame.efc_type == types[slot]) & (frame.efc_id == ids[slot]))
        assert jac[row, dof] != 0
        if types[slot] == LIMIT:
            assert jac[row, dof] == (1 if side == 'lower' else -1)
        rows.append(row)

    expected = {name: getattr(frame, name)[rows] for name in FIELDS if name != 'efc_J'}
    expected['efc_J'] = jac[rows]
    actual = {name: getattr(result, name)[env, active] for name in FIELDS}
    testing.assert_fields(actual, expected, 'constraint_assemble', dtype=dtype)
    cleared = {name: getattr(result, name)[env, ~active] for name in FIELDS if name != 'efc_D'}
    testing.assert_fields(cleared, {name: np.zeros_like(value) for name, value in cleared.items()},
                          'constraint_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('position, side', [(-.625, 'lower'), (.75, 'upper'), (.125, 'inside')])
def test_three_families(mjm, dtype, position, side):
    model = loader.put_model(mjm).cast(dtype)
    result = None
    for cases in (
        [(position, side, True, .75), (position, side, False, -.5), (position, side, True, -.75)],
        [(.125, 'inside', True, -.75), (-.625, 'lower', True, .5), (.75, 'upper', False, .75)],
    ):
        frames = []
        for value, _, enabled, velocity in cases:
            frame = mujoco.MjData(mjm)
            frame.qpos[:] = (.375, value)
            frame.qvel[:] = (-.25, velocity)
            frame.eq_active[mjm.equality('pair').id] = enabled
            frames.append(frame)
        data = loader.put_data(mjm, frames, model, dtype)
        if result is not None:
            data = result.replace(qpos=data.qpos, qvel=data.qvel, eq_active=data.eq_active)
        result = run_segment(model, data, 'constraint_assemble', device='reference')
        for env, frame in enumerate(frames):
            check_frame(mjm, frame, result, env, cases[env][1], dtype)
