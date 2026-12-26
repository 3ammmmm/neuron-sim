"""Solved loads, section balance and acceleration-stage sampling."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

POST = ('cacc', 'cfrc_ext', 'cfrc_int')
MOUNTS = ('base', 'hub', 'tip', 'peer')
SOURCES = ('contact', 'connect', 'weld', 'user')
LOAD = np.array([2.75, -1.25, 3.5, .25, -.625, .375])


def _scene():
    sensors = ''.join(f'''
      <force name="f_{body}" site="{body}"/><accelerometer site="{body}"/>
      <torque name="t_{body}" site="{body}"/><frameangacc objtype="site" objname="{body}"/>
      <framelinacc objtype="site" objname="{body}"/>''' for body in MOUNTS)
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="elliptic" jacobian="dense"/>
      <default><geom type="sphere" size=".1" mass=".75" contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" contype="1"/>
        <body name="base" pos=".1 -.2 .24"><joint type="slide" axis="0 0 1"/><geom/>
          <site name="base" pos=".02 .06 -.04" euler="13 -27 30"/>
          <body name="hub" pos=".12 .04 -.145"><joint name="spin" axis="0 0 1"/>
            <geom name="left" pos="-.14 .03 0" conaffinity="1" condim="6"/>
            <geom name="right" pos=".16 -.05 0" conaffinity="1" condim="6"/>
            <site name="hub" pos=".03 -.06 .07" euler="32 15 -25"/>
            <site name="pin" pos=".07 .1 .05"/><site name="plate" pos=".11 -.04 .08" euler="7 9 12"/>
            <body name="tip" pos=".18 .07 .11"><geom mass=".4" pos=".04 0 .03"/>
              <site name="tip" pos="-.05 .04 .02" euler="-15 25 45"/>
            </body>
          </body>
        </body>
        <body name="peer" pos=".38 -.13 .16" euler="3 5 11"><freejoint/><geom/>
          <site name="peer" pos=".07 -.09 .05" euler="25 -34 17"/>
          <site name="socket" pos="-.09 .08 0"/><site name="face" pos="-.05 -.06 .02"/>
        </body>
      </worldbody>
      <equality><connect site1="pin" site2="socket" solref=".15 1"/>
        <weld site1="plate" site2="face" torquescale=".75" solref=".15 1"/></equality>
      <actuator><motor name="drive" joint="spin" gear="1.75"/></actuator>
      <sensor><actuatorfrc actuator="drive"/><clock/>{sensors}
        <contact name="pick" geom1="floor" reduce="maxforce" num="1" data="force torque pos"/>
        <jointactuatorfrc joint="spin"/>
        <contact name="left" geom1="floor" geom2="left" data="force torque pos"/>
        <contact name="right" geom1="floor" geom2="right" data="force torque pos"/>
      </sensor></mujoco>''')


def _snapshot(scene, lane, change):
    state = mujoco.MjData(scene)
    lifted = change in ('lift', 'release')
    connected = change not in ('detach', 'release')
    state.qpos[:2] = [.18 if lifted else 0, .12 + .07 * lane]
    state.qvel[:] = [-.04, .33, .05, -.02, .01, -.08, .13, .07]
    state.ctrl[0] = .45 + lane * .125
    state.eq_active[:] = connected
    hub, tip = (scene.body(name).id for name in ('hub', 'tip'))
    state.xfrc_applied[hub] = LOAD * (lane + 1)
    state.xfrc_applied[tip] = -LOAD[::-1]
    if change == 'release':
        state.xfrc_applied[:] = 0
        state.ctrl[:] = 0
    mujoco.mj_forward(scene, state)
    assert not state.warning.number.any()
    assert state.ne == 9 * connected and state.ncon == 2 * (not lifted)
    assert state.nefc == state.ne + 6 * state.ncon
    if lifted or not connected:
        return state
    rows = {name: np.flatnonzero(state.efc_id[:state.ne] == index)
            for index, name in enumerate(('connect', 'weld'))}
    rows['contact'] = np.arange(state.ne, state.nefc)
    for indices in rows.values():
        assert state.efc_force[indices].any()
    if change in rows:
        state.efc_force[rows[change]] = 0
    elif change == 'user':
        state.xfrc_applied[:] = 0
    elif change == 'arm':
        state.xfrc_applied[hub, 3:] += np.cross([.15, -.09, .12], state.xfrc_applied[hub, :3])
    elif change == 'point':
        state.contact[0].pos[:] += [.04, -.08, .02]
    elif change == 'tie':
        for sign, contact in zip((-1, 1), state.contact, strict=True):
            start = contact.efc_address
            state.efc_force[start:start + 3] = [4, sign * .5, .25]
    elif change == 'motion':
        state.qacc[:2] += [2, -3]
        state.actuator_force[:] *= -2
        state.qfrc_actuator[:] *= -2
    return state


def _loads(scene, state):
    origins = state.subtree_com[scene.body_rootid]
    parts = {source: np.zeros_like(state.cfrc_ext) for source in SOURCES}

    def add(source, body, point, force, moment):
        if body:
            parts[source][body] += np.r_[moment + np.cross(point - origins[body], force), force]

    for body, applied in enumerate(state.xfrc_applied):
        add('user', body, state.xipos[body], applied[:3], applied[3:])
    for index, contact in enumerate(state.contact):
        local = np.empty(6)
        mujoco.mj_contactForce(scene, state, index, local)
        force, moment = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
        for sign, body in zip((-1, 1), scene.geom_bodyid[contact.geom], strict=True):
            add('contact', body, contact.pos, sign * force, sign * moment)
    for index, source in enumerate(('connect', 'weld')):
        rows = np.flatnonzero(state.efc_id[:state.ne] == index)
        if not rows.size:
            continue
        force = state.efc_force[rows[:3]]
        moment = np.zeros(3)
        if source == 'weld':
            angular = state.efc_J.reshape(-1, scene.nv)[rows[3:], -3:]
            moment = -state.body('peer').xmat.reshape(3, 3) @ (angular.T @ state.efc_force[rows[3:]])
        for sign, site in ((1, scene.eq_obj1id[index]), (-1, scene.eq_obj2id[index])):
            add(source, scene.site_bodyid[site], state.site_xpos[site], sign * force, sign * moment)
    return parts


def _inertia(scene, state):
    result = np.zeros_like(state.cfrc_int)
    jac = np.empty((6, scene.nv))
    rate = np.empty_like(jac)
    for body in range(1, scene.nbody):
        point = state.xipos[body]
        mujoco.mj_jacBodyCom(scene, state, jac[:3], jac[3:], body)
        mujoco.mj_jacDot(scene, state, rate[:3], rate[3:], point, body)
        acceleration = jac @ state.qacc + rate @ state.qvel
        force = scene.body_mass[body] * (acceleration[:3] - scene.opt.gravity)
        axes = state.ximat[body].reshape(3, 3)
        inertia = (axes * scene.body_inertia[body]) @ axes.T
        omega = jac[3:] @ state.qvel
        moment = inertia @ acceleration[3:] + np.cross(omega, inertia @ omega)
        arm = point - state.subtree_com[scene.body_rootid[body]]
        result[body] = np.r_[moment + np.cross(arm, force), force]
    return result


def _balance(scene, state, external, internal, parts):
    inertial = _inertia(scene, state)
    children = np.zeros_like(inertial)
    np.add.at(children, scene.body_parentid[1:], internal[1:])
    recovered = inertial + children - internal
    expected = sum(parts.values())
    for actual in (external, recovered):
        if external.dtype == np.float32:
            scale = sum(abs(part) for part in parts.values())
            if actual is recovered:
                scale += abs(inertial) + abs(state.cfrc_int)
                np.add.at(scale, scene.body_parentid[1:], abs(state.cfrc_int[1:]))
            ratio = abs(actual - expected) / (16 * np.finfo(np.float32).eps * (scale + 1))
            assert ratio.max() <= 1, f'body balance: {ratio.max()}'
        else:
            testing.assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint')


def _channels(scene):
    kinds = mujoco.mjtSensor
    scalar = (int(kinds.mjSENS_ACTUATORFRC), int(kinds.mjSENS_JOINTACTFRC))
    groups = {'sensor_acc_scalar': [], 'sensor_acc_frame': [], 'sensor_contact': []}
    for index, kind in enumerate(scene.sensor_type):
        if kind == kinds.mjSENS_CLOCK:
            continue
        owner = ('sensor_acc_scalar' if kind in scalar else
                 'sensor_contact' if kind == kinds.mjSENS_CONTACT else 'sensor_acc_frame')
        start = scene.sensor_adr[index]
        groups[owner].extend(range(start, start + scene.sensor_dim[index]))
    assert all(groups.values())
    return groups


def _readings(scene, state, readings, family, channels):
    expected = state.sensordata.copy()
    if family == 'sensor_contact' and readings.dtype == np.float32 and state.ncon == 2:
        candidates = np.stack([state.sensor(side).data for side in ('left', 'right')])
        norms = (candidates[:, :3] ** 2).sum(axis=1)
        if norms[0] == norms[1]:
            start = scene.sensor('pick').adr[0]
            interval = slice(start, start + candidates.shape[1])
            expected[interval] = candidates[np.argmin(np.linalg.norm(candidates - readings[interval], axis=1))]
    segment = 'sensor_acc' if family == 'sensor_contact' else family
    testing.assert_fields({'sensordata': readings[channels]}, {'sensordata': expected[channels]},
                          segment, dtype=readings.dtype)


def _run(scene, model, states, previous, dtype, mjref):
    if dtype == np.float32:
        for state in states:
            mjref.round_data_f32(state)
    entry = loader.put_data(scene, states, model, dtype)
    stale = {name: np.full_like(getattr(entry, name), np.nan) if previous is None else getattr(previous, name).copy()
             for name in (*POST, 'sensordata')}
    clock = scene.sensor_adr[scene.sensor_type == mujoco.mjtSensor.mjSENS_CLOCK]
    stale['sensordata'][:, clock] = -17
    result = run_segment(model, entry.replace(**stale), 'rne_postconstraint', device='reference')
    for lane, state in enumerate(states):
        mujoco.mj_rnePostConstraint(scene, state)
        testing.assert_fields({name: getattr(result, name)[lane] for name in POST},
                              {name: getattr(state, name) for name in POST}, 'rne_postconstraint', dtype=dtype)
        _balance(scene, state, result.cfrc_ext[lane], result.cfrc_int[lane], _loads(scene, state))
        if dtype == np.float32:
            mjref.round_data_f32(state)
        assert state.flg_rnepost
        state.sensordata[:] = np.nan
        mujoco.mj_sensorAcc(scene, state)
    for family, channels in _channels(scene).items():
        untouched = np.delete(np.arange(scene.nsensordata), channels)
        before = result.sensordata[:, untouched].copy()
        result = run_segment(model, result, family, device='reference')
        np.testing.assert_array_equal(result.sensordata[:, untouched], before)
        for lane, state in enumerate(states):
            _readings(scene, state, result.sensordata[lane], family, channels)
    np.testing.assert_array_equal(result.sensordata[:, clock], -17)
    return result


@pytest.fixture(params=[np.float32, np.float64], ids=['float32', 'float64'])
def replay(monkeypatch, request):
    from tests.support.mujoco_reference import mjref

    dtype = request.param
    scene = _scene()
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    return scene, loader.put_model(scene).cast(dtype), dtype, mjref


@pytest.mark.parametrize('change', [*SOURCES, 'arm', 'point', 'tie', 'release', 'detach', 'lift', 'motion'])
def test_same_frame_handoff(replay, change):
    scene, model, dtype, mjref = replay
    hub = scene.body('hub').id
    assert scene.body_dofnum[scene.body('tip').id] == 0
    previous = None
    for frame in ('mixed', change, 'mixed'):
        states = [_snapshot(scene, lane, frame if lane == 1 else 'mixed') for lane in range(3)]
        current = _run(scene, model, states, previous, dtype, mjref)
        if previous is None:
            baseline = current
            for part in _loads(scene, states[1]).values():
                assert part[hub, :3].any() and part[hub, 3:].any()
        else:
            for name in (*POST, 'sensordata'):
                lanes = slice(None) if frame == 'mixed' else [0, 2]
                np.testing.assert_array_equal(getattr(current, name)[lanes], getattr(baseline, name)[lanes])
            if frame == change:
                assert np.any(current.sensordata[1] != baseline.sensordata[1])
                if change in ('lift', 'release'):
                    np.testing.assert_array_equal(current.sensordata[1, _channels(scene)['sensor_contact']], 0)
                if change == 'release':
                    np.testing.assert_array_equal(current.cfrc_ext[1], 0)
                elif change not in ('motion', 'detach', 'lift'):
                    np.testing.assert_array_equal(current.cacc, baseline.cacc)
                    assert np.any(current.cfrc_ext[1, hub] != baseline.cfrc_ext[1, hub])
                    if change in ('arm', 'point'):
                        np.testing.assert_array_equal(current.cfrc_ext[..., 3:], baseline.cfrc_ext[..., 3:])
        previous = current


@pytest.mark.parametrize('fault', [*SOURCES, 'stale', 'world'])
def test_reject_bad_handoff(replay, fault):
    scene, model, dtype, mjref = replay
    state = _snapshot(scene, 1, 'mixed')
    correct = _run(scene, model, [state], None, dtype, mjref)
    if fault == 'world':
        axes = correct.site_xmat.copy()
        axes[:, scene.site('hub').id] = np.eye(3)
        bad = correct.replace(site_xmat=axes)
    else:
        other = _snapshot(scene, 1, 'release' if fault == 'stale' else fault)
        entry = loader.put_data(scene, [other], model, dtype)
        wrong = run_segment(model, entry, 'rne_postconstraint', device='reference')
        if fault in SOURCES:
            with pytest.raises(AssertionError, match='body balance:|cfrc_ext:'):
                _balance(scene, state, wrong.cfrc_ext[0], wrong.cfrc_int[0], _loads(scene, state))
        bad = correct.replace(cfrc_int=wrong.cfrc_int)
    family = 'sensor_acc_frame'
    sampled = run_segment(model, bad, family, device='reference')
    with pytest.raises(AssertionError, match='sensordata:'):
        _readings(scene, state, sampled.sensordata[0], family, _channels(scene)[family])


def test_tie_requires_one_complete_record(replay):
    scene, model, dtype, mjref = replay
    state = _snapshot(scene, 1, 'tie')
    result = _run(scene, model, [state], None, dtype, mjref)
    first, second = (state.sensor(side).data for side in ('left', 'right'))
    assert np.dot(first[:3], first[:3]) == np.dot(second[:3], second[:3])
    assert not np.array_equal(first[:3], second[:3]) and not np.array_equal(first[-3:], second[-3:])
    chosen = state.sensor('pick').data
    alternate = second if np.array_equal(chosen, first) else first
    start = scene.sensor('pick').adr[0]
    readings = result.sensordata[0].copy()
    readings[start:start + chosen.size] = alternate
    family = 'sensor_contact'
    channels = _channels(scene)[family]
    if dtype == np.float32:
        _readings(scene, state, readings, family, channels)
    else:
        with pytest.raises(AssertionError, match='sensordata:'):
            _readings(scene, state, readings, family, channels)
    readings[start:start + 3] = chosen[:3]
    with pytest.raises(AssertionError, match='sensordata:'):
        _readings(scene, state, readings, family, channels)
