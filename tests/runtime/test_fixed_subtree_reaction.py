"""Mixed eccentric loads across two fixed joints and a moving fork."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from tests.runtime.test_postconstraint_sensor_handoff import _inertia

POST = 'rne_postconstraint'
FIELDS = ('cacc', 'cfrc_ext', 'cfrc_int')
SOURCES = ('user', 'connect', 'contact')


def _scene(reverse):
    pin = '<site name="pin" pos=".065 -.08 .035"/>'
    pad = '<geom name="pad" size=".125" pos="-.055 .09 -.06"/>'
    inner, outer = ('shoe', 'bracket') if reverse else ('bracket', 'shoe')
    fittings = {'shoe': pad, 'bracket': pin}
    branch = f'''<body name="{inner}" pos=".22 -.07 -.09" euler="14 -19 7">
        <geom pos=".03 .01 -.02"/>{fittings[inner]}
        <body name="{outer}" pos=".13 .08 -.06" euler="-21 11 24">
          <geom pos="-.04 .02 .03"/>{fittings[outer]}
        </body></body>'''
    sibling = '''<body name="peer" pos="-.19 .1 .06"><joint axis="2 -1 3"/>
        <geom pos="-.08 .03 .05"/></body>'''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <compiler angle="degree" fusestatic="false"/>
      <option cone="elliptic" jacobian="dense"/>
      <default><geom size=".05" mass=".65" contype="0" conaffinity="0"/></default>
      <worldbody><geom name="ground" type="plane" size="2 2 .1"/>
        <site name="anchor" pos=".4 -.1 .18"/>
        <body name="fork" pos=".07 -.12 .31">
          <joint type="slide" axis="0 0 1"/><joint axis="1 2 4" range="-24 24"/>
          <geom/>{sibling + branch if reverse else branch + sibling}
        </body>
      </worldbody>
      <contact><pair geom1="ground" geom2="pad" condim="6" solref=".08 1"/></contact>
      <equality><connect site1="pin" site2="anchor" solref=".25 1"/></equality>
    </mujoco>''')


def _frame(scene, tip, lane, dtype, mjref):
    state = mujoco.MjData(scene)
    phase = lane / 128
    state.qpos[1:] = (scene.jnt_range[1, 1] if lane == 128 else -.31 + .6 * phase, .37 - phase)
    if lane != 1:
        state.qvel[:] = [-.12, .43 + phase, -.35]
    mujoco.mj_fwdPosition(scene, state)
    lifted = lane % 5 == 2
    state.qpos[0] = (.25 if lifted else .11 + .006 * phase) - state.geom('pad').xpos[2]
    state.xfrc_applied[tip] = np.array([2., -1.5, -3., .15, .38, -.24]) * (1 + phase)
    state.body('peer').xfrc_applied[:] = [-.25, .5, .75, .12, -.06, .08]
    for values in (state.qpos, state.qvel, state.xfrc_applied):
        values[:] = values.astype(dtype)
    mujoco.mj_forward(scene, state)
    if dtype == np.float32:
        mjref.round_data_f32(state)
        replay = copy.copy(state)
        mujoco.mj_collision(scene, replay)
        np.testing.assert_array_equal(replay.contact.geom, state.contact.geom)
        for original, rounded in zip(state.contact, replay.contact, strict=True):
            original.dist = rounded.dist
            original.pos[:] = rounded.pos
            original.frame[:] = rounded.frame
    assert state.ncon == int(not lifted) and state.ne == 3 and not state.warning.number.any()
    assert state.nefc == 3 + 6 * state.ncon
    return state


def _contacts(scene, model, states, runner):
    refs = [runner.mjref.contacts(scene, state) for state in states]
    replay = [runner.metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, ref)
              for state, ref in zip(states, refs, strict=True)]
    entry = loader.make_data(model, len(states), model.dtype).replace(
        geom_xpos=np.array([state.geom_xpos for state in states], model.dtype),
        geom_xmat=np.array([state.geom_xmat.reshape(-1, 3, 3) for state in states], model.dtype))
    actual = launcher.run_segment(model, entry, 'contact_assemble', device='reference')
    match = runner.metrics.match_contacts(scene, refs, loader.get_data(model, actual), 'contact_assemble',
                                          runner.metrics.Tolerances.load(), actual.dtype.name, actual.dtype,
                                          params=True, replay=replay)
    for report in match.results:
        assert report.ok, report.line()


def _parts(scene, state, tip):
    origin = state.body('fork').subtree_com
    parts = np.zeros((4, scene.nbody, 6))
    terms = np.zeros_like(parts)

    def add(index, body, point, force, moment=0):
        arm = point - origin
        parts[index, body] = np.r_[moment + np.cross(arm, force), force]
        products = abs(np.roll(arm, 1) * np.roll(force, -1)) + abs(np.roll(arm, -1) * np.roll(force, 1))
        terms[index, body] = np.r_[abs(moment) + products, abs(force)]

    for index, body in ((0, state.body(tip)), (3, state.body('peer'))):
        add(index, body.id, body.xipos, body.xfrc_applied[:3], body.xfrc_applied[3:])
    pin = scene.site('pin')
    owner = pin.bodyid[0]
    anchor = state.xpos[owner] + state.xmat[owner].reshape(3, 3) @ pin.pos
    add(1, owner, anchor, state.efc_force[:3])
    if state.ncon:
        contact = state.contact[0]
        assert contact.efc_address == 3 and contact.geom[1] == scene.geom('pad').id
        local = np.empty(6)
        mujoco.mj_contactForce(scene, state, 0, local)
        force, moment = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
        add(2, scene.geom('pad').bodyid[0], contact.pos, force, moment)
    return parts, terms


def _check(actual, expected, scale, dtype):
    testing.assert_fields(actual, expected, POST, dtype=dtype)
    if dtype == np.float32:
        for field, terms in scale.items():
            ratio = abs(actual[field] - expected[field]) / (16 * np.finfo(dtype).eps * (terms + 1))
            assert ratio.max() <= 1, (field, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fixed_subtree_reaction(monkeypatch, dtype, reverse, nenv):
    from tests.support.mujoco_reference import runner

    scene = _scene(reverse)
    if dtype == np.float32:
        scene = runner.mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    fork, peer = scene.body('fork').id, scene.body('peer').id
    mount, tip = sorted((scene.body('bracket').id, scene.body('shoe').id))
    assert (mount == scene.body('shoe').id) == reverse
    assert (peer < mount) == reverse
    np.testing.assert_array_equal(scene.body_parentid[[mount, tip, peer]], [fork, mount, fork])
    assert scene.body_dofnum[mount] == scene.body_dofnum[tip] == 0 < scene.body_dofnum[fork]
    states = [_frame(scene, tip, lane, dtype, runner.mjref) for lane in range(nenv)]
    _contacts(scene, model, states, runner)
    if dtype == np.float32:
        for state in states:
            runner.mjref.round_data_f32(state)
    cuts = np.eye(scene.nbody)
    cuts[[0, fork], 1:] = 1
    cuts[mount, tip] = 1
    inertia = np.stack([_inertia(scene, state) for state in states])
    loads, magnitudes = np.stack([_parts(scene, state, tip) for state in states], axis=1)
    active = np.array([bool(state.ncon) for state in states])
    assert np.all(np.linalg.norm(loads[active, :3].sum(axis=2).reshape(-1, 2, 3), axis=-1) > 0)
    for index, source in enumerate(('mixed', *SOURCES), start=-1):
        frames = [copy.copy(state) for state in states]
        for frame in frames:
            if source == 'user':
                frame.xfrc_applied[tip] = 0
            elif source == 'connect':
                frame.efc_force[:3] = 0
            elif source == 'contact':
                frame.efc_force[3:] = 0
        entry = loader.put_data(scene, frames, model, dtype)
        stale = {field: np.full_like(getattr(entry, field), np.nan) for field in FIELDS}
        result = launcher.run_segment(model, entry.replace(**stale), POST, device='reference')
        for frame in frames:
            mujoco.mj_rnePostConstraint(scene, frame)
        actual = {field: getattr(result, field) for field in FIELDS}
        reference = {field: np.stack([getattr(frame, field) for frame in frames]) for field in FIELDS}
        testing.assert_fields(actual, reference, POST, dtype=dtype)
        keep = np.arange(4) != index
        external = loads[:, keep].sum(axis=1)
        scale = magnitudes[:, keep].sum(axis=1)
        expected = dict(cfrc_ext=external, cfrc_int=cuts @ (inertia - external))
        terms = dict(cfrc_ext=scale, cfrc_int=cuts @ (abs(inertia) + scale))
        _check(actual, expected, terms, dtype)
        if source == 'mixed':
            mixed = actual
            full_terms = terms
            continue
        np.testing.assert_array_equal(actual['cacc'], mixed['cacc'])
        removed = loads[:, index]
        response = dict(cfrc_ext=-removed, cfrc_int=cuts @ removed)
        delta = {name: actual[name] - mixed[name] for name in response}
        _check(delta, response, {name: terms[name] + full_terms[name] for name in response}, dtype)
        for name, change in response.items():
            np.testing.assert_array_equal(np.any(delta[name] != 0, axis=-1), np.any(change != 0, axis=-1))
            np.testing.assert_array_equal(actual[name][:, peer], mixed[name][:, peer])
