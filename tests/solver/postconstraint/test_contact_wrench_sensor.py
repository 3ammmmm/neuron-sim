"""Compare body wrenches and opposite CONTACT declarations on one frozen solve."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_external_sum import postconstraint_external_sum

XML = '''<mujoco><option cone="{cone}"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .125"/>
    <body name="slider" pos=".25 -.5 .125"><freejoint/>
      <geom name="bar" type="capsule" size=".125 .375" quat=".5 .5 .5 .5" mass="2" condim="6"/>
    </body>
  </worldbody>
  <sensor>
    <contact geom1="floor" geom2="bar" reduce="netforce" data="force"/>
    <contact geom1="bar" geom2="floor" reduce="netforce" data="force"/>
  </sensor>
</mujoco>'''


def _solve(mjm, dtype, count):
    state = mujoco.MjData(mjm)
    state.qpos[2] = dtype((.5, .15, .112)[count])
    if count == 1:
        state.qpos[3:] = np.array([np.cos(.05), 0, np.sin(.05), 0], dtype=dtype)
    if count:
        state.qvel[:] = np.array([.23, -.17, -.3, .11, .31, -.21], dtype=dtype)
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    assert state.ncon == count and np.all(state.contact.efc_address >= 0)
    for field in (state.contact.frame, state.contact.pos, state.contact.dist, state.contact.friction,
                  state.efc_force, state.xipos, state.subtree_com):
        field[:] = field.astype(dtype)
    return state


def _contact_wrench(mjm, states, model, frame, metrics, mjref):
    expected = [mjref.contacts(mjm, state) for state in states]
    dtype = frame.efc_force.dtype
    match = metrics.match_contacts(
        mjm, expected, loader.get_data(model, frame), 'contact_assemble', metrics.Tolerances.load(),
        dtype.name, dtype.type, replay=[metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contacts)
                                       for state, contacts in zip(states, expected, strict=True)])
    for result in match.results:
        assert result.ok, result.line()
    decoded = contact_force(model, frame)
    assert decoded.dtype == dtype
    local = np.zeros_like(decoded)
    for env, state in enumerate(states):
        mapping = match.slot_to_mj[env]
        assert sorted(mapping.values()) == list(range(state.ncon))
        slots = sorted(mapping, key=mapping.get)
        result = metrics.check_contact_force(mjm, state, decoded[env, slots], dtype.name)
        assert result.ok, result.line()
        wrench = np.empty((state.ncon, 6))
        for index in range(state.ncon):
            mujoco.mj_contactForce(mjm, state, index, wrench[index])
        local[env, slots] = wrench
        if state.ncon == 2:
            assert np.any(state.contact.pos[0] != state.contact.pos[1])
            assert np.all(wrench[:, 0] > 0)
            forces = np.einsum('ni,nij->nj', wrench[:, :3], state.contact.frame.reshape(2, 3, 3))
            root = mjm.body_rootid[mjm.body('slider').id]
            arms = state.contact.pos - state.subtree_com[root]
            assert np.any(np.cross(arms, forces).sum(axis=0) != 0)
    return postconstraint_contact_wrench(model, frame, local)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('case', ['single', 'double', 'loaded'])
def test_contact_wrench_sensor(monkeypatch, dtype, cone, case):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone))
    model = loader.put_model(mjm).cast(dtype)
    body = mjm.body('slider').id
    solved = _solve(mjm, dtype, 1 if case == 'single' else 2)
    states = [solved]
    if case == 'loaded':
        loaded = copy.copy(solved)
        loaded.xfrc_applied[body] = (7, -11, 13, -2, 3, 5)
        states.extend([loaded, _solve(mjm, dtype, 0)])
    for state in states:
        mujoco.mj_rnePostConstraint(mjm, state)
        mujoco.mj_sensorAcc(mjm, state)

    assert np.any(solved.cfrc_ext[body, :3] != 0)
    frame = loader.put_data(mjm, states, model, dtype)
    frame = frame.replace(sensordata=np.full_like(frame.sensordata, np.nan),
                          cfrc_ext=np.full_like(frame.cfrc_ext, np.nan))
    contact = _contact_wrench(mjm, states, model, frame, metrics, mjref)
    user = np.zeros_like(frame.xfrc_applied)
    force, torque = np.split(frame.xfrc_applied[:, body], 2, axis=-1)
    arm = frame.xipos[:, body] - frame.subtree_com[:, model.body_rootid[body]]
    user[:, body, :3] = torque + np.cross(arm, force)
    user[:, body, 3:] = force
    zero = np.zeros_like(user)
    total = postconstraint_external_sum(contact, zero, zero, user)
    testing.assert_fields({'cfrc_ext': total}, {'cfrc_ext': np.stack([state.cfrc_ext for state in states])},
                          'rne_postconstraint', dtype=dtype)

    readings = contact_netforce_writeback.run(model, frame).sensordata
    reference = np.stack([state.sensordata for state in states])
    assert np.any(reference[0, :3] != 0)
    testing.assert_fields({'sensordata': readings}, {'sensordata': reference}, 'sensor_acc', dtype=dtype)
    net = contact[:, body, 3:]
    testing.assert_fields({'sensordata': np.concatenate((net, -net), axis=1)}, {'sensordata': reference},
                          'sensor_acc', dtype=dtype)
    if case == 'loaded':
        np.testing.assert_array_equal(readings[0], readings[1])
        np.testing.assert_array_equal(readings[2], 0)
        assert np.all(total[0, body] != total[1, body])
