"""Switch the assembled velocity ports, never passing a temporal row cache."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.iterative_step_state import IterativeStepState, PGSHistory
from neuron_sim.solver.pgs.pgs_mixed_history.reference import pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step.reference import pgs_rigid_step
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step
from tests.support.cases.solver_transition_reference import ARMS, DT, FRAMES, SUBSTEPS, replay

equal = np.testing.assert_array_equal


@pytest.fixture(scope='module')
def model():
    source = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".125" cone="elliptic"/>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <default><geom size=".1" contype="0" conaffinity="0"/></default>
      <worldbody><geom name="wall" type="plane" size="1 1 .1"/>
        <body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <geom name="left"/><geom name="right"/><geom name="middle"/></body>
        <body><joint type="slide" axis="1 0 0" range="-1 1"/><geom mass="1"/></body>
      </worldbody><contact>
        <pair geom1="wall" geom2="left" condim="1"/>
        <pair geom1="wall" geom2="right" condim="1"/>
        <pair geom1="wall" geom2="middle" condim="1"/>
      </contact></mujoco>''')
    return loader.put_model(source)


def _check(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual - expected) / bound)
    assert ratio <= 1, (ratio, np.unravel_index(np.argmax(np.abs(actual - expected) / bound), actual.shape))


def _motion(actual, expected, dtype):
    for values, reference in zip(actual, expected, strict=True):
        assert values.dtype == dtype
        equal(values[:, 0], reference[:, 0])
        _check(values, reference)


def _initial(scale):
    xpos = np.zeros((len(scale), 3, 3), scale.dtype)
    xpos[:, 1, 1] = scale / 8
    xpos[:, 2, 0] = -scale / 16
    xquat = np.zeros((len(scale), 3, 4), scale.dtype)
    xquat[..., 0] = 1
    cvel = np.zeros((len(scale), 3, 6), scale.dtype)
    cvel[:, 1, 2] = scale / 8
    return xpos, xquat, cvel


def _assemble(model, motion, scale, index):
    """Prescribe synthetic post-assembly rows at the current COMs."""
    candidates, side = FRAMES[index]
    xpos, xquat, velocity = motion
    data = loader.make_data(model, len(scale), scale.dtype)
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    data.xipos[:] = data.subtree_com[:] = xpos
    data.xquat[:] = xquat
    data.xmat[:] = np.eye(3)
    cosine, sine = xquat[:, 1, 0], xquat[:, 1, 3]
    data.xmat[:, 1, 0, 0] = data.xmat[:, 1, 1, 1] = 1 - 2 * sine**2
    data.xmat[:, 1, 1, 0] = 2 * cosine * sine
    data.xmat[:, 1, 0, 1] = -2 * cosine * sine
    data.ximat[:] = data.xmat
    data.cvel[:] = velocity
    data.cvel[:, 1, 4] -= scale * (16 + index) / 16
    data.cvel[:, 1, 2] += scale / 16
    data.cvel[:, 2, 3] -= side * scale / 2
    data.qvel[:, :3] = data.cvel[:, 1, 3:]
    data.qvel[:, 3:6] = data.cvel[:, 1, :3]
    data.qvel[:, 6] = data.cvel[:, 2, 3]
    data.xaxis[:, 1, 0] = 1
    if side:
        row = int(side < 0)
        data.efc_active[:, row] = True
        data.efc_J[:, row, 6] = side
        data.efc_aref[:, row] = (.125 - side * data.qvel[:, 6]) / DT
        data.efc_pos[:, row] = -1 / 64
    data.contact_cand[:] = candidates
    for slot, key in enumerate(candidates):
        if key < 0:
            continue
        data.contact_geom[:, slot] = (0, key + 1)
        data.contact_dim[:, slot] = 1
        data.contact_frame[:, slot] = np.eye(3)[[1, 2, 0]]
        data.contact_pos[:, slot] = xpos[:, 1]
        data.contact_pos[:, slot, 0] += ARMS[key]
        data.contact_dist[:, slot] = -1 / 256
        data.efc_active[:, 2 + slot] = True
        data.efc_J[:, 2 + slot, 1] = 1
        data.efc_J[:, 2 + slot, 5] = ARMS[key]
    return IterativeStepState(model, data)


def _pgs(state, history, iterations, ref):
    data = state.data
    inverse = np.broadcast_to(np.eye(7, dtype=data.dtype), (data.nenv, 7, 7))
    rigid = pgs_rigid_step(**state.rigid(iterations, history))
    mixed = pgs_mixed_history(**state.mixed(inverse, iterations, history))
    sample, = ref.samples
    seed = pgs_rigid_step(**state.rigid(0, history))
    equal(rigid.source, np.broadcast_to(ref.source, rigid.source.shape))
    equal(mixed.source, np.broadcast_to(ref.joint_source, mixed.source.shape))
    _check(seed.impulse[..., 0], ref.seed)
    _check(mixed.seed_impulse, ref.joint_seed)
    equal(rigid.history.valid, state.valid)
    equal(mixed.history.valid, data.efc_active[:, :2])
    equal(rigid.history.impulse, rigid.impulse)
    equal(mixed.history.impulse, mixed.impulse)
    equal(rigid.round_impulse[..., 1:], 0)
    equal(rigid.round_impulse.shape[1], iterations)
    equal(mixed.round_impulse.shape[1], iterations)
    for sweep, (total, speed, spin) in enumerate(sample.rounds):
        _check(rigid.round_impulse[:, sweep, :, 0], total)
        _check(rigid.round_cvel[:, sweep, 1, 4], speed)
        _check(rigid.round_cvel[:, sweep, 1, 2], spin)
        _check(mixed.round_impulse[:, sweep], sample.load[:, None] * data.efc_active[:, :2])
        _check(mixed.round_qvel[:, sweep, 6], ref.exit[2][:, 2, 3])
    equal(rigid.cvel, rigid.round_cvel[:, -1])
    equal(mixed.qvel, mixed.round_qvel[:, -1])
    equal(rigid.impulse, rigid.round_impulse[:, -1])
    equal(mixed.impulse, mixed.round_impulse[:, -1])
    cvel = rigid.cvel.copy()
    cvel[:, 2, 3] = mixed.qvel[:, 6]
    xpos = data.xipos + DT * cvel[..., 3:]
    quat = data.xquat.astype(np.float64)
    for orientation, spin in zip(quat[:, 1], cvel[:, 1, :3].astype(np.float64), strict=True):
        mujoco.mju_quatIntegrate(orientation, spin, DT)
    return (xpos, quat.astype(data.dtype), cvel), PGSHistory(mixed.history, rigid.history)


def _tgs(state, iterations, ref):
    args = state.temporal(SUBSTEPS, iterations, restitution=.25)
    contact = tgs_contact_step(**args)
    joint = tgs_contact_joint(**state.temporal(SUBSTEPS, iterations, joints=True, restitution=.25),
                              beta=.75, max_impulse=.375)
    result = state.temporal_exit(joint)
    clock = np.arange(SUBSTEPS + 1) * DT / SUBSTEPS
    equal(result.entry, np.broadcast_to(clock[:-1], result.entry.shape))
    equal(result.end, np.broadcast_to(clock[1:], result.end.shape))
    equal(contact.impulse[..., 1:], 0)
    equal(joint.contact_impulse, contact.impulse)
    equal(joint.contact_target, contact.target)
    equal(joint.arm, contact.arm)
    equal(joint.gap, contact.gap)
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        equal(getattr(joint, name)[:, :2], getattr(contact, name)[:, :2])
    for step, sample in enumerate(ref.samples):
        _check(contact.arm[:, :, step, 1, 0], sample.lever)
        _check(contact.arm[:, :, step, 1, 1], sample.rise)
        _check(contact.gap[:, :, step], sample.gap)
        _check(contact.bounce[:, :, step], sample.bounce)
        _check(contact.target[:, :, step], sample.target)
        total = sample.rounds[-1][0]
        _check(contact.impulse[:, :, step, 0], total)
        equal(joint.contact_active[:, :, step], total > 0)
        active = state.data.efc_active[:, :2] & sample.active[:, None]
        equal(joint.joint_active[:, :, step], active)
        _check(joint.joint_impulse[:, :, step], active * [1, -1] * sample.load[:, None])
        velocity = np.concatenate((joint.angular[:, :, step], joint.linear[:, :, step]), axis=-1)
        _motion((joint.xpos[:, :, step], joint.xquat[:, :, step], velocity), sample.motion, state.data.dtype)
    equal(result.xpos, joint.xpos[:, :, -1])
    equal(result.xquat, joint.xquat[:, :, -1])
    equal(result.cvel, velocity)
    return (result.xpos, result.xquat, result.cvel), None


@pytest.mark.parametrize('sequence', ['PP', 'TT', 'PT', 'TP'])
@pytest.mark.parametrize('nenv', [7, 129])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('iterations', [1, 3])
def test_transition(model, sequence, nenv, dtype, iterations):
    scale = 1 + np.arange(nenv, dtype=dtype) / 256
    motion = _initial(scale)
    history = None
    for index, ref in enumerate(replay(sequence, nenv, iterations)):
        state = _assemble(model, motion, scale, index)
        data = state.data
        _motion((data.xipos, data.xquat, data.cvel), ref.entry, dtype)
        equal(state.source[:, 2:], np.broadcast_to(FRAMES[index][0], state.valid.shape))
        if sequence[index % 2] == 'P':
            motion, history = _pgs(state, history, iterations, ref)
        else:
            motion, history = _tgs(state, iterations, ref)
            if index == 0:
                assert np.all(motion[2][:, 2, 3] != ref.samples[0].motion[2][:, 2, 3])
        _motion(motion, ref.exit, dtype)
        if FRAMES[index][1]:
            assert np.all(motion[2][:, 1, 4] > data.cvel[:, 1, 4])
            assert np.all(motion[2][:, 2, 3] != data.cvel[:, 2, 3])
        else:
            equal(motion[2], data.cvel)
