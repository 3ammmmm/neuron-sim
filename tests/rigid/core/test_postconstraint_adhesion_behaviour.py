"""Fixed solved loads: one spatial cable and two adhesive contacts on the same leaf."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.rigid.tendons.test_spatial_tendon_body_force_behaviour import _check_path
from tests.rigid.core.test_postconstraint_multi_adhesion import _reference

_XML = """
<mujoco>
  <option cone="{cone}"/>
  <default><geom contype="0" conaffinity="0" size=".125" mass="1"/></default>
  <worldbody>
    <geom name="wall" type="plane" size="2 2 .1" quat="1 0 1 0"/>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <site name="anchor" pos=".34375 2 .46875"/>
    <body name="root"><joint type="slide" axis="1 0 0"/><geom/>
      <body name="pad"><joint type="slide" axis="0 0 1"/>
        <inertial mass="2" diaginertia="1 1 1" pos=".5 -.375 .125"/>
        <geom name="tip" size=".25"/><site name="eye" pos=".125 0 .25"/>
      </body>
    </body>
    <body name="other" pos="3 0 0"><joint type="slide" axis="0 1 0"/><geom/></body>
  </worldbody>
  <contact>
    <pair geom1="wall" geom2="tip" condim="6" adhesion="128"/>
    <pair geom1="floor" geom2="tip" condim="4" adhesion="256"/>
  </contact>
  <tendon><spatial name="line"><site site="eye"/><site site="anchor"/></spatial></tendon>
  <actuator><motor tendon="line"/></actuator>
</mujoco>
"""
_FIELDS = ('cacc', 'cfrc_ext', 'cfrc_int')


def _solve(scene, dtype, touching, env):
    state = mujoco.MjData(scene)
    state.qpos[:2] = dtype(.21875 if touching else .625)
    state.qvel[:] = dtype(env * .125)
    state.ctrl[0] = -1024 - 128 * env
    state.qfrc_applied[-1] = 32 + env
    mujoco.mj_forward(scene, state)
    assert state.ncon == (2 if touching else 0)
    assert np.all(state.contact.efc_address >= 0)
    for field in (state.efc_force, state.qacc, state.cdof, state.cdof_dot, state.cvel, state.cinert,
                  state.subtree_com, state.wrap_xpos, state.site_xpos, state.contact.pos, state.contact.frame,
                  state.contact.dist, state.contact.friction, state.contact.adhesion):
        field[:] = field.astype(dtype)
    return state


def _contacts(scene, model, data, states, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = [mjref.contacts(scene, state) for state in states]
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, record)
                  for state, record in zip(states, records, strict=True)]
    match = metrics.match_contacts(scene, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, dtype, params=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()

    adhesion = np.zeros_like(data.contact_dist)
    local = contact_force(model, data)
    expected = np.zeros(data.cfrc_ext.shape)
    for env, state in enumerate(states):
        slots = slot_of_contact(scene, state, model)
        assert np.all(slots >= 0) and len(np.unique(slots)) == state.ncon
        np.testing.assert_array_equal(data.contact_geom[env, slots], state.contact.geom)
        adhesion[env, slots] = state.contact.adhesion
        local[env, slots, 0] -= adhesion[env, slots]
        check = metrics.check_contact_force(scene, state, local[env, slots], data.dtype.name)
        assert check.ok, check.line()
        isolated = copy.copy(state)
        isolated.actuator_force[:] = 0
        for index, slot in enumerate(slots):
            point = np.zeros_like(local)
            point[env, slot] = local[env, slot]
            wrench = postconstraint_contact_wrench(model, data, point)[env]
            reference = _reference(scene, isolated, index)
            testing.assert_fields({'cfrc_ext': wrench}, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=dtype)
            expected[env] += reference
    contact = postconstraint_adhesion(model, data, adhesion)
    np.testing.assert_array_equal(contact, postconstraint_contact_wrench(model, data, local))
    testing.assert_fields({'cfrc_ext': contact}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)
    return contact, expected


def _frame(scene, model, states, dtype):
    solved = loader.put_data(scene, states, model, dtype)
    data = launcher.run_segment(model, solved, 'tendon', device='reference')
    _check_path(data, states, dtype)
    contact, contact_ref = _contacts(scene, model, data, states, dtype)
    tendon = spatial_tendon_body_force(model, data.ten_wrapadr, data.ten_wrapnum, data.wrap_obj,
                                       data.wrap_xpos, data.actuator_force, data.subtree_com)
    isolated = testing.staged(scene, states)
    for state in isolated:
        state.contact.efc_address[:] = -1
    tendon_ref = np.stack([_reference(scene, state) for state in isolated])
    testing.assert_fields({'cfrc_ext': tendon}, {'cfrc_ext': tendon_ref}, 'rne_postconstraint', dtype=dtype)
    cacc = post_cacc_from_motion(model, data.cdof, data.cdof_dot, data.qvel, data.qacc)
    zero = np.zeros_like(tendon)
    result = postconstraint_force_handoff(model, data.replace(cacc=cacc), contact=contact, tendon=tendon,
                                          equality=zero, user=zero)
    answers = testing.staged(scene, states, 'mj_rnePostConstraint')
    expected = {name: np.stack([getattr(answer, name) for answer in answers]) for name in _FIELDS}
    actual = {name: getattr(result, name) for name in _FIELDS}
    testing.assert_fields(actual, expected, 'rne_postconstraint', dtype=dtype)
    external = contact_ref + tendon_ref
    net = postconstraint_body_wrench(data.cinert, data.cvel, expected['cacc'].astype(dtype), external.astype(dtype))
    replay = {'cfrc_ext': external, 'cfrc_int': postconstraint_force_scan(model, net)}
    testing.assert_fields(actual, replay, 'rne_postconstraint', dtype=dtype)
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('change', ['cable_only', 'cable_with_contacts', 'wall', 'floor', 'wall_without_cable'])
def test_same_leaf(monkeypatch, dtype, cone, change):
    from tests.support.mujoco_reference import mjref

    scene = mujoco.MjModel.from_xml_string(_XML.format(cone=cone))
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    touching = change != 'cable_only'
    cases = (False, True, True) if touching else (False,)
    states = [_solve(scene, dtype, active, env) for env, active in enumerate(cases)]
    env = int(touching)
    if change == 'wall_without_cable':
        states[env].actuator_force[0] = 0
    if touching:
        np.testing.assert_array_equal(np.sort(states[env].contact.adhesion), [128, 256])
    before = _frame(scene, model, states, dtype)
    state = copy.copy(states[env])
    pad = scene.body('pad').id
    if change.startswith('cable'):
        state.actuator_force[0] -= 2048
        point, anchor = state.wrap_xpos.reshape(-1, 3)[:2]
        force = 2048 * (anchor - point) / np.linalg.norm(anchor - point)
    else:
        wall = change.removesuffix('_without_cable')
        index, = np.flatnonzero(state.contact.geom[:, 0] == scene.geom(wall).id)
        record = state.contact[index]
        record.adhesion += 2048
        point = record.pos
        force = -2048 * record.frame[:3]
    states[env] = state
    after = _frame(scene, model, states, dtype)
    arm = point - state.subtree_com[model.body_rootid[pad]]
    wrench = np.r_[np.cross(arm, force), force]
    assert np.any(wrench[:3]) and np.any(wrench[3:])
    external = np.zeros(before['cfrc_ext'].shape)
    external[env, pad] = wrench
    internal = np.zeros_like(external)
    for body in (pad, scene.body('root').id, 0):
        internal[env, body] = -wrench
    np.testing.assert_array_equal(after['cacc'], before['cacc'])
    assert np.any(before['cfrc_int'][env, scene.body('other').id])
    for name, expected in (('cfrc_ext', external), ('cfrc_int', internal)):
        delta = after[name] - before[name]
        testing.assert_fields({name: delta}, {name: expected}, 'rne_postconstraint', dtype=dtype)
        unchanged = ~np.any(expected, axis=-1)
        np.testing.assert_array_equal(delta[unchanged], 0)
        active = expected != 0
        error = np.abs(delta[active] - expected[active])
        for count in (0, 2):
            assert np.all(error < np.abs(delta[active] - count * expected[active]))
