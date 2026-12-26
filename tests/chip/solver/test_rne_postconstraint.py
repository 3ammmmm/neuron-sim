"""Replay prescribed contact rows and eccentric loads without collision detection.

Separate the free couple from each root-relative force moment on Trainium.
Signed rigid rotation, with all postconstraint scans on trn2.
Equal resultant wrenches across a fixed branch, distinct internal cuts on trn2.
Separate inertial acceleration from accelerometer readings on Trainium.
C solve exit -> one resident Trainium segment.
"""

import copy
import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.solver.postconstraint.rne_postconstraint import reference as numpy_ref
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING
from tests.support import fixtures as testing
from tests.chip.solver.test_post_body_net_force import _cuts
from tests.support.chip_probe import Probe
from tests.chip.sensors.test_sensor_acc_frame import _check as _sensor_specific_force_check, _close
from tests.solver.postconstraint.test_rne_site_acceleration_observation import FRAME, POST as SENSOR_SPECIFIC_FORCE_POST, TOLS, runner
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments
from tests.support.chip_probe import ENGINES, resources
from tests.solver.postconstraint.test_rne_postconstraint import MODELS, SEGMENT
from tests.support import segment_chip_measure as chip_measure
from tests.support.cases.cases import CASES as DIRECT_ENTRY_CASES, rebuild
from tests.solver.postconstraint.test_rne_tree_chain import _FIELDS, _reference

pytestmark = pytest.mark.chip

POST = 'rne_postconstraint'
FIELDS = BINDING.writes
CASES = ('unloaded', 'contact', 'user', 'both', 'partial')
XML = '''<mujoco>
  <option gravity="0 0 -8" cone="elliptic"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 .1"/>
    <body name="carriage" pos="0 0 .25"><joint type="slide" axis="1 0 0"/>
      <geom mass="2" size=".125"/>
      <body name="mount"><geom mass="1" size=".125"/>
        <body name="pad" pos="1 1 0">
          <inertial pos="0 0 0" mass="1" diaginertia=".125 .125 .125"/>
          <geom name="tip" pos=".25 0 0" size=".25"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact><pair geom1="floor" geom2="tip" condim="6"/></contact>
</mujoco>'''


def _snapshot(scene, case, lane):
    state = mujoco.MjData(scene)
    sign = -1 if lane >= 128 else 1
    state.qpos[0] = (lane % 8) / 16
    state.qacc[0] = 2 * sign
    mujoco.mj_kinematics(scene, state)
    mujoco.mj_comPos(scene, state)
    mujoco.mj_comVel(scene, state)
    pad = scene.body('pad').id
    center = state.xipos[pad]
    origin = state.subtree_com[scene.body_rootid[pad]]
    normal = 1024 + lane % 16
    rows = np.array([normal, sign * 32, -sign * 16, 2, sign * 4, -2])
    expected = np.zeros(6)
    if case in ('contact', 'both', 'partial'):
        contact = mujoco.MjContact()
        contact.geom[:] = [scene.geom('floor').id, scene.geom('tip').id]
        contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
        contact.dim = 6
        contact.frame[:] = [0, 0, 1, 1, 0, 0, 0, 1, 0]
        contact.pos[:] = center + [.25, 0, -.25]
        contact.friction[:] = 1
        contact.solref[:] = [.02, 1]
        contact.solimp[:] = [.9, .95, .001, .5, 2]
        assert mujoco.mj_addContact(scene, state, contact) == 0
        force, torque = rows.reshape(2, 3) @ contact.frame.reshape(3, 3)
        expected[:3] = torque + np.cross(contact.pos - origin, force)
        expected[3:] = force
    mujoco.mj_makeConstraint(scene, state)
    mujoco.mj_referenceConstraint(scene, state)
    if state.ncon:
        assert state.nefc == 6 and state.contact[0].efc_address == 0
        state.efc_force[:] = rows
    if case in ('user', 'both', 'partial'):
        load = state.xfrc_applied[pad]
        load[:] = [sign * 128, sign * 64, sign * 256, 16, -8, sign * 32]
        if case == 'partial':
            load[:] = [-sign * 32, sign * 16, 1 - normal, 0, 0, -2]
        expected[:3] += load[3:] + np.cross(center - origin, load[:3])
        expected[3:] += load[:3]
    mujoco.mj_rnePostConstraint(scene, state)
    np.testing.assert_array_equal(state.cfrc_ext[pad], expected)
    return state, expected


def _launch(model, data, case):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    resident = launcher.run_segment(model, data, POST, device='trn')
    record = launcher.last_run()
    assert record['executed'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    for item in launches:
        assert item['kernel'] == POST and item['executed'] == 'chip' and item['seconds'] > 0
        assert item['sbuf_peak'] <= _conv.CAPACITY
    return _testing.resident_view(model, resident).read(*FIELDS)


@pytest.fixture(scope='module')
def setup():
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from tests.support import kernel_contract_checks as _testing

    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference.kernel_compare import metrics

        scene = mujoco.MjModel.from_xml_string(XML)
        assert scene.body_parentid.tolist() == [0, 0, 1, 2]
        assert scene.body_dofnum.tolist() == [0, 1, 0, 0]
        model = loader.put_model(scene)
        _testing.instruction_report(rne_postconstraint.build(model))
        tolerances = metrics.Tolerances.load().for_model('*')

        def score(field, actual, reference):
            bounds = tolerances.lookup(POST, field, 'float32')
            return metrics.check_array(field, actual, reference, *bounds, np.float32)

        yield scene, model, score


def _replay(setup, case, nenv):
    from tests.support import kernel_contract_checks as _testing

    scene, model, score = setup
    states, wrenches = zip(*(_snapshot(scene, case, lane) for lane in range(nenv)), strict=True)
    data = loader.put_data(scene, states, model, np.float32)
    assert np.all(data.efc_active == (case in ('contact', 'both', 'partial')))
    reference = {field: np.stack([getattr(state, field) for state in states]) for field in FIELDS}
    data = data.replace(**{field: np.full_like(getattr(data, field), np.nan) for field in FIELDS})
    actual = _launch(model, data, case)
    expected = numpy_ref.run(model, data)
    _testing.assert_kernel_fields(POST, '*', actual, {field: getattr(expected, field) for field in FIELDS})
    for field in FIELDS:
        result = score(field, actual[field], reference[field])
        assert result.ok and result.n == reference[field].size, result.line()
        np.testing.assert_array_equal(actual[field], reference[field])
    np.testing.assert_array_equal(actual['cfrc_ext'][:, -1], wrenches)
    return data, actual, reference


@pytest.fixture(scope='module')
def batch(setup):
    return {case: _replay(setup, case, 129) for case in CASES}


@pytest.mark.parametrize('nenv', [1, 7])
def test_short_batch(setup, nenv):
    _replay(setup, 'both', nenv)


@pytest.mark.parametrize('case', CASES)
def test_load_path(batch, case):
    _, actual, _ = batch[case]
    baseline = batch['unloaded'][1]
    external = actual['cfrc_ext']
    np.testing.assert_array_equal(external[:, :-1], 0)
    np.testing.assert_array_equal(actual['cacc'], baseline['cacc'])
    delta = actual['cfrc_int'] - baseline['cfrc_int']
    np.testing.assert_array_equal(delta, np.broadcast_to(-external[:, -1:], delta.shape))
    if case == 'unloaded':
        np.testing.assert_array_equal(external, 0)
    elif case == 'partial':
        np.testing.assert_array_equal(external[:, -1, 3:], np.tile([0, 0, 1], (129, 1)))
        assert np.all(abs(external[:, -1, 1]) > 0)
    else:
        assert external[0, -1, 3] * external[128, -1, 3] < 0
        if case == 'both':
            for field in ('cfrc_ext', 'cfrc_int'):
                combined = batch['contact'][1][field] + batch['user'][1][field] - baseline[field]
                np.testing.assert_array_equal(actual[field], combined)


@pytest.mark.parametrize('fault', ['double_user', 'missing_arm'])
def test_reject_fault(setup, batch, fault):
    _, model, score = setup
    data, _, reference = batch['partial']
    if fault == 'double_user':
        changed = data.replace(xfrc_applied=2 * data.xfrc_applied)
    else:
        changed = data.replace(xipos=data.subtree_com[:, model.body_rootid].copy())
    wrong = _launch(model, changed, fault)
    for field in ('cfrc_ext', 'cfrc_int'):
        result = score(field, wrong[field], reference[field])
        assert not result.ok and result.n == reference[field].size and np.isfinite(result.err), result.line()


CONTACT_COUPLE_POST = 'rne_postconstraint'
CONTACT_COUPLE_FIELDS = BINDING.writes
CONTACT_COUPLE_CASES = {
    'centered': (0, 0, 0),
    'couple': (0, 0, 1),
    'arm': (1, 2, 0),
    'sum': (1, 2, 1),
    'partial': (1, 2, -.5),
    'cancel_first': (1, 2, -1),
    'cancel_second': (1, 2, -2),
    'opposed': (-1, 1, 1),
    'reversed': (1, 2, 1),
}
CONTACT_COUPLE_XML = '''<mujoco>
  <option gravity="0 0 0" cone="elliptic"/>
  <default><joint type="slide"/><geom size=".25" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="lower">
      <joint axis="1 0 0"/><joint axis="0 1 0"/>
      <inertial pos="0 0 .25" mass="1" diaginertia="1 1 1"/>
      <body pos="0 0 -.25"><joint axis="1 0 0"/><joint axis="0 1 0"/><geom name="bottom"/></body>
    </body>
    <body name="upper">
      <joint axis="1 0 0"/><joint axis="0 1 0"/>
      <inertial pos="0 0 -.25" mass="1" diaginertia="1 1 1"/>
      <body pos="0 0 .25"><joint axis="1 0 0"/><joint axis="0 1 0"/><geom name="top"/></body>
    </body>
  </worldbody>
  <contact><pair geom1="bottom" geom2="top" condim="6" friction="1 1 1 1 1"/></contact>
</mujoco>'''


def snapshot(scene, case, lane):
    first, second, couple = CONTACT_COUPLE_CASES[case]
    state = mujoco.MjData(scene)
    point = np.array([lane / 256, -lane / 512, 0.])
    arms = np.outer([first, second], [.125, .25, 0.])
    joints = state.qpos.reshape(2, 2, 2)
    joints[:, 0] = point[:2] - 2 * arms[:, :2]
    joints[:, 1] = 2 * arms[:, :2]
    mujoco.mj_kinematics(scene, state)
    mujoco.mj_comPos(scene, state)
    mujoco.mj_comVel(scene, state)
    np.testing.assert_array_equal(point - state.subtree_com[[1, 3]], arms)
    contact = mujoco.MjContact()
    contact.dim = 6
    reverse = case == 'reversed'
    contact.geom[:] = [1, 0] if reverse else [0, 1]
    contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
    contact.pos[:] = point
    contact.frame[:] = [0, 0, 1, 1, 0, 0, 0, 1, 0]
    if reverse:
        contact.frame.reshape(3, 3)[[0, 2]] *= -1
    contact.friction[:] = scene.pair_friction[0]
    contact.solref[:] = scene.pair_solref[0]
    contact.solimp[:] = scene.pair_solimp[0]
    assert mujoco.mj_addContact(scene, state, contact) == 0
    mujoco.mj_makeConstraint(scene, state)
    mujoco.mj_referenceConstraint(scene, state)
    assert state.ncon == 1 and state.nefc == 6 and state.contact[0].efc_address == 0
    scale = 1 + lane
    rows = scale * np.array([32, 4, -2, -1.25 * couple, 8 * couple, -4 * couple])
    if reverse:
        rows[[1, 4]] *= -1
    assert np.linalg.norm(rows[1:] / contact.friction) < rows[0]
    state.efc_force[:] = rows
    decoded = np.empty(6)
    mujoco.mj_contactForce(scene, state, 0, decoded)
    np.testing.assert_array_equal(decoded, rows)
    mujoco.mj_rnePostConstraint(scene, state)
    return state


def replay(scene, model, case, nenv):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    states = [snapshot(scene, case, lane) for lane in range(nenv)]
    reference = {name: np.stack([getattr(state, name) for state in states]) for name in CONTACT_COUPLE_FIELDS}
    data = loader.put_data(scene, states, model, np.float32)
    assert data.efc_active.all() and data.efc_force.shape == (nenv, 6)
    data = data.replace(**{name: np.full_like(getattr(data, name), np.nan) for name in CONTACT_COUPLE_FIELDS})
    resident = launcher.run_segment(model, data, CONTACT_COUPLE_POST, device='trn')
    record = launcher.last_run()
    assert record['executed'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]
    for item in launches:
        assert item['kernel'] == CONTACT_COUPLE_POST and item['executed'] == 'chip' and item['seconds'] > 0
        assert item['sbuf_peak'] <= _conv.CAPACITY
    actual = _testing.resident_view(model, resident).read(*CONTACT_COUPLE_FIELDS)
    testing.assert_fields(actual, reference, CONTACT_COUPLE_POST, dtype=np.float32)
    expected = numpy_ref.run(model, data)
    _testing.assert_kernel_fields(CONTACT_COUPLE_POST, '*', actual,
                                  {name: getattr(expected, name) for name in CONTACT_COUPLE_FIELDS})

    scale = 1 + np.arange(nenv)[:, None]
    force = scale * [4, -2, 32]
    torque = scale * CONTACT_COUPLE_CASES[case][2] * [8, -4, -1.25]
    arms = data.contact_pos[:, :1] - data.subtree_com[:, [1, 3]]
    moments = np.cross(arms, force[:, None])
    external = np.zeros_like(reference['cfrc_ext'])
    external[:, 2, :3] = -torque - moments[:, 0]
    external[:, 4, :3] = torque + moments[:, 1]
    external[:, 2, 3:] = -force
    external[:, 4, 3:] = force
    internal = -external[:, [0, 2, 2, 4, 4]]
    internal[:, 0] = internal[:, 1] + internal[:, 3]
    np.testing.assert_array_equal(actual['cfrc_ext'], external)
    np.testing.assert_array_equal(actual['cfrc_int'], internal)
    np.testing.assert_array_equal(actual['cacc'], 0)
    return data, actual, moments, launches


@pytest.fixture(scope='module')
def contact_couple_setup():
    scene = mujoco.MjModel.from_xml_string(CONTACT_COUPLE_XML)
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 0, 3])
    np.testing.assert_array_equal(scene.geom_bodyid, [2, 4])
    return scene, loader.put_model(scene)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CONTACT_COUPLE_CASES)
def test_contact_couple(contact_couple_setup, case, nenv):
    replay(*contact_couple_setup, case, nenv)


SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (0, -1))
ANGULAR_INERTIA_POST = 'rne_postconstraint'
SCENE = """<mujoco>
  <compiler fusestatic="false"/>
  <option gravity="0 0 0"/>
  <worldbody><body name="hub" pos=".1 -.2 .3">
    <joint axis="1 -2 3" pos=".05 -.1 .04"/>
    <inertial mass="1.3" pos=".1 .03 -.05" diaginertia=".08 .13 .17"/>
    <body name="arm" pos=".35 -.12 .17" euler="18 11 -23">
      <inertial mass=".8" pos=".07 .1 -.03" diaginertia=".05 .09 .12"/>
      <body name="tip" pos=".13 .26 -.28" euler="-32 17 39">
        <inertial mass=".6" pos="-.1 .12 .04" diaginertia=".04 .07 .09"/>
      </body>
    </body>
    <body name="peer" pos="-.26 .21 -.13" euler="27 -25 14">
      <inertial mass=".9" pos=".06 -.03 .08" diaginertia=".06 .08 .11"/>
    </body>
  </body></worldbody>
</mujoco>"""


def _frames(scene):
    for index in range(22):
        for speed, acceleration in SIGNS:
            frame = mujoco.MjData(scene)
            frame.qpos[0] = -.7 + index / 16
            frame.qvel[0] = speed * (1.5 + index / 32)
            mujoco.mj_forward(scene, frame)
            assert frame.nefc == frame.ncon == 0
            frame.qacc[0] = acceleration * (2.5 - index / 32)
            mujoco.mj_rnePostConstraint(scene, frame)
            yield frame


def _mechanics(scene, frame):
    axis = frame.xaxis[0]
    omega, alpha = axis * frame.qvel[0], axis * frame.qacc[0]
    radius = frame.xipos - frame.xanchor[0]
    arm = frame.xipos - frame.subtree_com[1]
    rotation = frame.ximat.reshape(-1, 3, 3)
    inertia = (rotation * scene.body_inertia[:, None, :]) @ rotation.swapaxes(-1, -2)
    tangent = scene.body_mass[:, None] * np.cross(alpha, radius)
    radial = scene.body_mass[:, None] * np.cross(omega, np.cross(omega, radius))
    gyro = np.cross(omega, inertia @ omega)
    odd = np.column_stack((inertia @ alpha + np.cross(arm, tangent), tangent))
    even = np.column_stack((gyro + np.cross(arm, radial), radial))
    return odd, even, arm, gyro


def _check(actual, expected, magnitude):
    error = abs(actual - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (magnitude + 1))
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return dict(max_abs=float(error.max()), max_bound_ratio=float(ratio.max()))


@pytest.fixture(scope='module')
def rotation():
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from tests.support import kernel_contract_checks as _testing

    scene = mujoco.MjModel.from_xml_string(SCENE)
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 2, 1])
    np.testing.assert_array_equal(scene.body_dofnum, [0, 1, 0, 0, 0])
    frames = list(_frames(scene))
    kernel = rne_postconstraint.build(loader.put_model(scene))
    probe = Probe(replace(kernel, reads=kernel.input_names))
    arrays = {name: np.stack([getattr(frame, name) for frame in frames]).astype(np.float32)
              for name in kernel.input_names}
    reference = {name: np.stack([getattr(frame, name) for frame in frames]) for name in kernel.writes}
    report = dict(resources=probe.stats, launches_us={}, fields={})
    for size in (1, 128, len(frames)):
        lanes = np.arange((size + 127) // 128 * 128)
        lanes[size:] = 0
        probe.bind(*(arrays[name][lanes].reshape(len(lanes), *shape[1:])
                     for name, shape in zip(kernel.input_names, kernel.shapes, strict=True)))
        elapsed = probe.launch()
        assert len(elapsed) == len(lanes) // 128
        report['launches_us'][size] = elapsed
        actual = {}
        for name, value in zip(kernel.writes, probe.read(), strict=True):
            np.testing.assert_array_equal(value[size:], value[lanes[size:]])
            actual[name] = value[:size, 0]
        expected = {name: value[:size] for name, value in reference.items()}
        _testing.assert_kernel_fields(ANGULAR_INERTIA_POST, '*', actual,
                                      {name: value.astype('f') for name, value in expected.items()})
        testing.assert_fields(actual, expected, ANGULAR_INERTIA_POST, dtype=np.float32)
        np.testing.assert_array_equal(actual['cfrc_ext'], 0)
        for name, value in actual.items():
            report['fields'][name] = _check(value.astype(float), expected[name], abs(expected[name]))
    references = [_mechanics(scene, frame) for frame in frames[::len(SIGNS)]]
    terms = tuple(np.stack(values) for values in zip(*references, strict=True))
    loads = actual['cfrc_int'].astype(float).reshape(-1, len(SIGNS), scene.nbody, 6)
    return loads, _cuts(scene.body_parentid), terms


@pytest.mark.parametrize(('speed', 'acceleration'), SIGNS)
def test_signed_subtrees(rotation, speed, acceleration):
    loads, cuts, (odd, even, _, _) = rotation
    expected = cuts @ (acceleration * odd + speed**2 * even)
    magnitude = cuts @ (abs(odd) + speed**2 * abs(even))
    _check(loads[:, SIGNS.index((speed, acceleration))], expected, magnitude)


@pytest.mark.parametrize('component', ['alpha', 'radial', 'gyro', 'speed_odd', 'mixed', 'rest'])
def test_parity(rotation, component):
    loads, cuts, (odd, even, arm, gyro) = rotation
    positive, reverse, negative, both, stopped, stopped_reverse = loads.transpose(1, 0, 2, 3)
    quadratic = (positive + reverse + negative + both) / 4
    scale = (abs(cuts @ (odd + even)) + abs(cuts @ (even - odd))) / 2
    if component == 'alpha':
        _check((positive + reverse - negative - both) / 4, cuts @ odd, scale)
    elif component == 'speed_odd':
        _check((positive - reverse + negative - both) / 4, 0, scale)
    elif component == 'mixed':
        _check((positive - reverse - negative + both) / 4, 0, scale)
    elif component == 'rest':
        _check((stopped - stopped_reverse) / 2, cuts @ odd, abs(cuts @ odd))
    elif component == 'radial':
        assert np.min(np.linalg.norm(even[:, 1:, 3:], axis=-1)) > .01
        _check(quadratic[..., 3:], cuts @ even[..., 3:], scale[..., 3:])
    else:
        assert np.min(np.linalg.norm(gyro[:, 1:], axis=-1)) > .01
        moment = np.cross(arm, even[..., 3:])
        assert np.min(np.linalg.norm(moment[:, 2], axis=-1)) > .01
        _check(quadratic[..., :3] - cuts @ moment, cuts @ gyro, scale[..., :3] + cuts @ abs(moment))


SHARES = {'parent': 0, 'child': 1, 'split': .375}


@pytest.fixture(scope='module')
def device():
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint

    scene = mujoco.MjModel.from_xml_string('''<mujoco>
      <compiler fusestatic="false"/>
      <option gravity="0 0 -8"/>
      <worldbody><body name="root" pos=".5 -.25 1">
        <joint type="slide" axis="0 0 1"/><joint axis="0 0 1"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".125 .125 .125"/>
        <body name="parent" pos=".25 -.5 .25">
          <inertial pos=".125 0 .125" mass="1" diaginertia=".125 .125 .125"/>
          <body name="child" pos="-.5 .25 .5" quat=".5 .5 .5 .5">
            <inertial pos=".25 -.125 0" mass="1" diaginertia=".125 .125 .125"/>
          </body>
        </body>
        <body name="peer" pos="-.25 .5 0">
          <inertial pos="0 .25 0" mass="1" diaginertia=".125 .125 .125"/>
        </body>
      </body>
      <body name="counterweight" pos="-1 1 .5">
        <inertial pos="0 0 0" mass="4" diaginertia=".5 .5 .5"/>
      </body></worldbody></mujoco>''')
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 2, 1, 0])
    np.testing.assert_array_equal(scene.body_dofnum, [0, 2, 0, 0, 0, 0])
    kernel = rne_postconstraint.build(loader.put_model(scene))
    probe = Probe(replace(kernel, reads=kernel.input_names))
    return scene, probe


def _internal_cut_distribution_frames(scene, nenv):
    frames = []
    for lane in range(nenv):
        state = mujoco.MjData(scene)
        state.qpos[0] = lane / 128
        if lane != 1:
            state.qvel[:] = (-.25, .5 + (lane % 5) / 8)
        mujoco.mj_forward(scene, state)
        assert state.ncon == state.nefc == 0
        state.qacc[:] = (.75, -.5 + (lane % 3) / 8)
        frames.append(state)
    return frames


def _run(scene, probe, frames):
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    size = len(frames)
    inputs = {name: np.array([getattr(frame, name) for frame in frames]) for name in kernel.reads}
    for values in inputs.values():
        np.testing.assert_array_equal(values, values.astype(np.float32))
    batches = list(kernel.batches(SimpleNamespace(nenv=size, **inputs)))
    probe.bind(*(np.concatenate(parts) for parts in zip(*batches, strict=True)))
    elapsed = probe.launch()
    assert len(elapsed) == len(batches)
    actual = {}
    for name, output in zip(kernel.writes, probe.read(), strict=True):
        np.testing.assert_array_equal(output[size:], np.repeat(output[:1], len(output) - size, axis=0))
        actual[name] = output[:size, 0]
    for frame in frames:
        mujoco.mj_rnePostConstraint(scene, frame)
    reference = {name: np.stack([getattr(frame, name) for frame in frames]) for name in kernel.writes}
    testing.assert_fields(actual, reference, kernel.segment, dtype=np.float32)
    _testing.assert_kernel_fields(kernel.segment, '*', actual,
                                  {name: values.astype(np.float32) for name, values in reference.items()})
    errors = {name: float(abs(actual[name] - values).max()) for name, values in reference.items()}
    for name, values in reference.items():
        np.testing.assert_array_equal(actual[name], values, err_msg=name)
    return actual, dict(execute_us=elapsed, max_abs=errors)


@pytest.fixture(scope='module', params=[1, 7, 129])
def distribution(device, request):
    scene, probe = device
    frames = _internal_cut_distribution_frames(scene, request.param)
    parent, child = (scene.body(name).id for name in ('parent', 'child'))
    point = np.array([-.25, .75, .125])
    scale = np.array([(-1)**lane * (1 + (lane % 7) / 8) for lane in range(len(frames))])[:, None]
    force = scale * [2, -3, 5]
    torque = scale * [-1, 4, 3]
    origin = np.stack([frame.body('root').subtree_com for frame in frames])
    for body in (0, parent, child):
        offset = np.stack([frame.subtree_com[body] for frame in frames]) - origin
        assert np.all(np.any(np.cross(offset, force) != 0, axis=1))
    resultant = np.column_stack((torque + np.cross(point - origin, force), force))
    assert np.all(resultant != 0)
    baseline, stats = _run(scene, probe, frames)
    runs = {}
    report = dict(nenv=len(frames), baseline=stats)
    for case, share in SHARES.items():
        for body, weight in ((parent, 1 - share), (child, share)):
            for lane, frame in enumerate(frames):
                moment = torque[lane] + np.cross(point - frame.xipos[body], force[lane])
                frame.xfrc_applied[body] = weight * np.r_[force[lane], moment]
        runs[case], report[case] = _run(scene, probe, frames)
        delta = runs[case]['cfrc_int'] - baseline['cfrc_int']
        report[case]['child_delta_lane0'] = delta[0, child].tolist()
        report[case]['root_delta_lane0'] = delta[0, 1].tolist()
    return baseline, runs, resultant, parent, child


@pytest.mark.parametrize('case', SHARES)
def test_internal_cut(distribution, case):
    baseline, runs, resultant, parent, child = distribution
    actual = runs[case]
    np.testing.assert_array_equal(actual['cacc'], baseline['cacc'])
    np.testing.assert_array_equal(baseline['cfrc_ext'], 0)
    external = np.zeros_like(actual['cfrc_ext'])
    external[:, child] = SHARES[case] * resultant
    external[:, parent] = (1 - SHARES[case]) * resultant
    np.testing.assert_array_equal(actual['cfrc_ext'], external)
    delta = actual['cfrc_int'] - baseline['cfrc_int']
    expected = np.zeros_like(delta)
    expected[:, [0, 1, parent]] = -resultant[:, None]
    expected[:, child] = -external[:, child]
    np.testing.assert_array_equal(delta, expected)
    np.testing.assert_array_equal(actual['cfrc_int'][:, :child], runs['parent']['cfrc_int'][:, :child])


OUTPUTS = (*BINDING.writes, 'sensordata')
SITES = ('aligned', 'tilted')
MODES = ('fall', 'supported', 'loaded')


def _source(mjm, index):
    group, mode = divmod(index, len(MODES))
    data = mujoco.MjData(mjm)
    mujoco.mju_axisAngle2Quat(data.qpos[3:], np.array([2., -1., 2.]) / 3, group / 32)
    if MODES[mode] == 'supported':
        data.xfrc_applied[1, :3] = -mjm.body_mass[1] * mjm.opt.gravity
    elif MODES[mode] == 'loaded':
        data.xfrc_applied[1, :3] = (2 + group / 16, -3, .75 - group / 32)
    mujoco.mj_forward(mjm, data)
    mujoco.mj_rnePostConstraint(mjm, data)
    mujoco.mj_sensorAcc(mjm, data)
    assert data.flg_rnepost and not data.warning.number.any()
    return data


def _case(mjm, sources, segment):
    spec = runner.seglib.get(segment)
    expected = [{'dense': {name: getattr(data, name).copy() for name in spec.writes}} for data in sources]
    return runner.Case(spec, segment, 'sensor_specific_force', 'specific_force.xml', None, len(sources), 0, 0, 1,
                       mjm, mjm, [], expected, {})


@pytest.fixture(scope='module', params=['0 0 -9.81', '.75 -2 -3.5'])
def sensor_specific_force_batch(request):
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="{request.param}"/>
      <worldbody><body><freejoint/>
        <inertial mass="2" pos="0 0 0" diaginertia=".3 .4 .5"/>
        <site name="aligned"/><site name="tilted" euler="32 -47 19"/>
      </body></worldbody>
      <sensor>
        <accelerometer name="aligned" site="aligned"/><clock name="guard"/>
        <framelinacc name="specific" objtype="site" objname="aligned"/>
        <accelerometer name="tilted" site="tilted"/>
      </sensor></mujoco>''')
    sources = [_source(mjm, index) for index in range(129)]
    model = loader.put_model(mjm).cast(np.float32)
    entry = loader.put_data(mjm, sources, model, np.float32)
    for name in OUTPUTS:
        getattr(entry, name).fill(np.nan)
    guard = mjm.sensor('guard').adr[0]
    entry.sensordata[:, guard] = -1 - np.arange(entry.nenv)
    view = _testing.resident_view(model, entry)
    peaks = {}
    for segment in (SENSOR_SPECIFIC_FORCE_POST, FRAME):
        assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
        record = launcher.last_run()
        assert record['executed'] == 'chip' and not record['uploads']
        events = record['launches']
        assert [event['nenv'] for event in events] == [128, 1]
        assert all(event['executed'] == 'chip' and event['kernel'] == segment for event in events)
        peaks[segment] = events[0]['sbuf_peak']
    actual = view.read(*OUTPUTS)
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in actual.values())
    np.testing.assert_array_equal(actual['sensordata'][:, guard], entry.sensordata[:, guard])
    ratios, errors = {}, {}
    numpy_ref = entry
    for segment in (SENSOR_SPECIFIC_FORCE_POST, FRAME):
        numpy_ref = launcher.run_segment(model, numpy_ref, segment, device='reference')
        case = _case(mjm, sources, segment)
        _sensor_specific_force_check(case, actual, numpy_ref, ratios, errors)
    axes = {site: np.stack([data.site(site).xmat for data in sources]).reshape(-1, 3, 3) for site in SITES}
    slots = {}
    for name in (*SITES, 'specific'):
        start = mjm.sensor(name).adr[0]
        slots[name] = slice(start, start + 3)
    return SimpleNamespace(case=case, axes=axes, slots=slots, gravity=mjm.opt.gravity,
                           world=np.stack([data.qacc[:3] for data in sources]),
                           force=np.stack([data.xfrc_applied[1, :3] for data in sources]), mass=mjm.body_mass[1],
                           **actual)


def _local(axes, vector):
    return np.einsum('eji,ej->ei', axes, vector)


@pytest.mark.parametrize('mode', MODES)
def test_specific_force(sensor_specific_force_batch, mode):
    rows = slice(MODES.index(mode), None, len(MODES))
    world = sensor_specific_force_batch.world[rows]
    if mode == 'fall':
        _close(world, sensor_specific_force_batch.gravity)
    elif mode == 'supported':
        _close(world, 0.)
    else:
        assert np.all(np.linalg.norm(sensor_specific_force_batch.force[rows], axis=1) > 0)
        _close(world, sensor_specific_force_batch.gravity
               + sensor_specific_force_batch.force[rows] / sensor_specific_force_batch.mass)
    specific = world - sensor_specific_force_batch.gravity
    _close(sensor_specific_force_batch.cacc[rows, 0, 3:], -sensor_specific_force_batch.gravity)
    _close(sensor_specific_force_batch.cacc[rows, 1, :3], 0.)
    _close(sensor_specific_force_batch.cacc[rows, 1, 3:], specific)
    _close(sensor_specific_force_batch.cfrc_ext[rows, 1, 3:], sensor_specific_force_batch.force[rows])
    _close(sensor_specific_force_batch.sensordata[rows, sensor_specific_force_batch.slots['specific']], specific)
    for site in SITES:
        _close(sensor_specific_force_batch.sensordata[rows, sensor_specific_force_batch.slots[site]],
               _local(sensor_specific_force_batch.axes[site][rows], specific))


def test_mount_rotation(sensor_specific_force_batch):
    for site in SITES:
        axes = sensor_specific_force_batch.axes[site]
        np.testing.assert_array_equal(axes[::3], axes[1::3])
        np.testing.assert_array_equal(axes[::3], axes[2::3])
        reading = sensor_specific_force_batch.sensordata[:, sensor_specific_force_batch.slots[site]]
        _close(np.einsum('eij,ej->ei', axes, reading),
               sensor_specific_force_batch.world - sensor_specific_force_batch.gravity)
    aligned, tilted = (sensor_specific_force_batch.sensordata[:, sensor_specific_force_batch.slots[site]]
                       for site in SITES)
    assert np.all(np.any(aligned[1::3] != tilted[1::3], axis=1))


@pytest.mark.parametrize('fault', ['world', 'rotated_world', 'double_gravity', 'wrong_mount'])
def test_reject_fault_sensor_specific_force(sensor_specific_force_batch, fault):
    wrong = sensor_specific_force_batch.sensordata.copy()
    wrong[:, sensor_specific_force_batch.slots['tilted']] = {
        'world': sensor_specific_force_batch.world,
        'rotated_world': _local(sensor_specific_force_batch.axes['tilted'], sensor_specific_force_batch.world),
        'double_gravity': _local(sensor_specific_force_batch.axes['tilted'],
                                 sensor_specific_force_batch.world - 2 * sensor_specific_force_batch.gravity),
        'wrong_mount': _local(sensor_specific_force_batch.axes['aligned'],
                              sensor_specific_force_batch.world - sensor_specific_force_batch.gravity),
    }[fault]
    check, = runner.compare(sensor_specific_force_batch.case, {'sensordata': wrong}, TOLS, 'float32', 'float32')
    assert not check.ok and check.kind == 'value' and check.err > check.tol, check.line()


CONTACT_MOMENT_POST, OBS = 'rne_postconstraint', 'sensor_acc_frame'
CONTACT_MOMENT_FIELDS = BINDING.writes
CONTACT_MOMENT_TOLS = metrics.Tolerances.load()
CONTACT_MOMENT_CASES = ('couple', 'reverse', 'unequal', 'left', 'right', 'empty', 'mixed', 'spin', 'turned', 'moving')
CONTACT_MOMENT_XML = '''<mujoco>
  <option gravity="0 0 0" solver="Newton" tolerance="1e-12"/>
  <default><geom size=".125" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><freejoint/><geom name="a"/></body>
    <body><freejoint/><inertial pos="0 .125 0" mass="2" diaginertia=".25 .25 .25"/>
      <body name="bar"><geom name="left" pos="-.375 0 0"/><geom name="right" pos=".375 0 0"/>
        <site name="gauge" pos=".125 -.25 .0625" quat=".5 .5 .5 .5"/>
        <site name="other" pos="-.25 .125 -.125"/>
      </body>
    </body>
    <body><freejoint/><geom name="b"/></body>
  </worldbody>
  <contact><pair geom1="a" geom2="left" condim="1"/><pair geom1="right" geom2="b" condim="1"/></contact>
  <sensor><clock/><force site="gauge"/><torque site="gauge"/><torque site="other"/>
    <accelerometer site="gauge"/><framelinacc objtype="site" objname="other"/>
    <frameangacc objtype="body" objname="bar"/></sensor>
</mujoco>'''


def _state(scene, case, lane):
    state = mj.MjData(scene)
    pose = state.qpos.reshape(3, 7)
    if case in ('turned', 'moving'):
        pose[1, 3:] = .5
    axes = np.empty(9)
    mj.mju_quat2Mat(axes, pose[1, 3:])
    left = 20 if case in ('empty', 'right') else 15
    right = 20 if case in ('empty', 'left') else 14 if case == 'unequal' else 15
    sign = -1 if case == 'reverse' else 1
    pose[:, :3] = np.array([[-24, 0, -sign * left], [0, 0, 0], [24, 0, sign * right]]) @ axes.reshape(3, 3).T / 64
    pose[:, :3] += np.array([lane, -lane, lane % 7]) / 32
    if case in ('spin', 'moving'):
        state.qvel[6:12] = [.125, -.25, .0625, .5, -.25, .125]
    if case in ('mixed', 'moving'):
        state.xfrc_applied[scene.body('bar').id] = [1, -2, 3, -.5, .75, .25]
    mj.mj_forward(scene, state)
    assert not state.warning.number.any() and state.flg_rnepost
    assert state.ncon == state.nefc == (left < 16) + (right < 16)
    assert np.all(state.efc_force > 0)
    return state


def _ratio(segment, field, actual, expected, *, enforce=True):
    floor, limit = CONTACT_MOMENT_TOLS.lookup(segment, field, 'chip')
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    ratio = float(metrics.scaled(actual, expected, floor).max(initial=0) / limit)
    if enforce:
        assert ratio <= 1, (segment, field, ratio)
    return ratio


@harness_path()
def _match(scene, model, states, entry):
    refs = [mjref.contacts(scene, state) for state in states]
    replay = [metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, ref)
              for state, ref in zip(states, refs, strict=True)]
    key = segments.tolerance_key(segments.get('contact_assemble'), mjm=scene)
    match = metrics.match_contacts(scene, refs, loader.get_data(model, entry), key, CONTACT_MOMENT_TOLS, 'chip',
                                   np.float32, params=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    addresses = make_constraint_layout(model).contact_efc_address
    rows = np.zeros_like(entry.efc_force, dtype=np.float64)
    for lane, (state, mapping) in enumerate(zip(states, match.slot_to_mj, strict=True)):
        assert sorted(mapping.values()) == list(range(state.ncon))
        np.testing.assert_array_equal(sorted(mapping), np.flatnonzero(entry.contact_cand[lane] >= 0))
        for slot, index in mapping.items():
            contact = state.contact[index]
            assert contact.dim == 1 and contact.efc_address >= 0
            rows[lane, addresses[slot]] = state.efc_force[contact.efc_address]
    np.testing.assert_array_equal(entry.efc_active, rows > 0)
    np.testing.assert_array_equal(entry.efc_force, rows.astype(np.float32))
    return _ratio('forward', 'efc_force', entry.efc_force, rows)


def _contact_moment_launch(model, entry):
    from neuron_sim.runtime import device as _device

    logs = []
    resident = entry
    for segment in (CONTACT_MOMENT_POST, OBS):
        result = launcher.run_segment(model, resident, segment, device='trn')
        record = launcher.last_run()
        assert isinstance(result, _device.DeviceData) and record['execution'] == 'chip'
        if segment == OBS:
            assert result is resident and record['uploads'] == record['bytes_in'] == 0
        resident = result
        batches = [min(128, entry.nenv - start) for start in range(0, entry.nenv, 128)]
        assert [item['nenv'] for item in record['launches']] == batches
        for item, alloc in zip(record['launches'], _device.last_allocations(), strict=True):
            assert item['kernel'] == alloc['kernel'] == segment and item['executed'] == 'chip'
            assert item['nenv'] == alloc['nenv'] and sum(item['instructions'].values()) > 0
            assert 0 < item['sbuf_peak'] <= 212984 and 0 < alloc['sbuf_allocated'] <= 212984
            logs.append(item | alloc)
    got = {name: _device.read_field(resident, name) for name in (*CONTACT_MOMENT_FIELDS, 'sensordata')}
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in got.values())
    np.testing.assert_array_equal(got['sensordata'][:, 0], -17)
    return got, logs


def _sum_ratio(actual, terms, label):
    expected = np.sum(terms, axis=0)
    bound = 16 * np.finfo(np.float32).eps * (np.sum(np.abs(terms), axis=0) + 1)
    ratio = float(np.max(np.abs(actual - expected) / bound))
    assert ratio <= 1, (label, ratio)
    return ratio


def _balance(scene, state, got):
    bar = scene.body('bar').id
    origins = state.subtree_com[scene.body_rootid]
    forces, couples = np.split(state.xfrc_applied, 2, axis=1)
    terms = [np.c_[couples, forces], np.c_[np.cross(state.xipos - origins, forces), np.zeros_like(forces)]]
    points = [(state.xipos[bar], forces[bar], couples[bar])]
    for index, contact in enumerate(state.contact):
        local = np.empty(6)
        mj.mj_contactForce(scene, state, index, local)
        force, couple = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
        part = np.zeros_like(state.cfrc_ext)
        for sign, body in zip((-1, 1), scene.geom_bodyid[contact.geom], strict=True):
            part[body] = sign * np.r_[couple + np.cross(contact.pos - origins[body], force), force]
            if body == bar:
                points.append((contact.pos, sign * force, sign * couple))
        terms.append(part)
    assert len(points) == state.ncon + 1
    if state.ncon == 2:
        assert np.linalg.norm(points[1][0] - points[2][0]) > .5
    errors = {'external': _sum_ratio(got['cfrc_ext'], terms, 'external')}
    jac, rate = np.empty((6, scene.nv)), np.empty((6, scene.nv))
    mj.mj_jacBodyCom(scene, state, jac[:3], jac[3:], bar)
    mj.mj_jacDot(scene, state, rate[:3], rate[3:], state.xipos[bar], bar)
    acc = jac @ state.qacc + rate @ state.qvel
    axes = state.ximat[bar].reshape(3, 3)
    inertia = (axes * scene.body_inertia[bar]) @ axes.T
    omega = jac[3:] @ state.qvel
    inertial = scene.body_mass[bar] * (acc[:3] - scene.opt.gravity)
    angular = inertia @ acc[3:] + np.cross(omega, inertia @ omega)
    readings = got['sensordata'].astype(np.float64)
    for site, start in enumerate((4, 7)):
        origin = state.site_xpos[site]
        rotation = state.site_xmat[site].reshape(3, 3)
        moments = [angular, np.cross(state.xipos[bar] - origin, inertial)]
        moments.extend(-torque - np.cross(point - origin, force) for point, force, torque in points)
        errors[f'torque_{site}'] = _sum_ratio(rotation @ readings[start:start + 3], moments, 'site moment')
        if site == 0:
            errors['force'] = _sum_ratio(rotation @ readings[1:4], [inertial, *(-p[1] for p in points)], 'force')
    return errors


def _contact_moment_run(scene, model, nenv):
    cases = [CONTACT_MOMENT_CASES[lane % len(CONTACT_MOMENT_CASES)] for lane in range(nenv)]
    states = [_state(scene, case, lane) for lane, case in enumerate(cases)]
    entry = loader.put_data(scene, states, model, np.float32)
    errors = {'forward.efc_force': _match(scene, model, states, entry)}
    for name in ('qacc', 'qfrc_constraint'):
        errors['forward.' + name] = _ratio('forward', name, getattr(entry, name),
                                           np.stack([getattr(state, name) for state in states]))
    stale = {name: np.full_like(getattr(entry, name), np.nan) for name in (*CONTACT_MOMENT_FIELDS, 'sensordata')}
    stale['sensordata'][:, 0] = -17
    entry = entry.replace(**stale)
    got, logs = _contact_moment_launch(model, entry)
    replay = [copy.copy(state) for state in states]
    for lane, state in enumerate(replay):
        mjref.round_data_f32(state)
        mj.mj_rnePostConstraint(scene, state)
        for key, value in _balance(scene, state, {name: array[lane] for name, array in got.items()}).items():
            errors[key] = max(errors.get(key, 0), value)
    for name in CONTACT_MOMENT_FIELDS:
        errors['same.' + name] = _ratio(CONTACT_MOMENT_POST, name, got[name],
                                        np.stack([getattr(s, name) for s in replay]))
        errors['diagnostic.' + name] = _ratio(CONTACT_MOMENT_POST, name, got[name],
                                              np.stack([getattr(s, name) for s in states]), enforce=False)
    for lane, state in enumerate(replay):
        for name in CONTACT_MOMENT_FIELDS:
            getattr(state, name)[:] = got[name][lane]
        assert state.flg_rnepost
        state.sensordata[:] = np.nan
        mj.mj_sensorAcc(scene, state)
    for key, segment, sources in [('same', OBS, replay), ('forward', 'forward', states)]:
        errors[key + '.sensordata'] = _ratio(segment, 'sensordata', got['sensordata'][:, 1:],
                                            np.stack([state.sensordata[1:] for state in sources]))
    witnesses = {}
    for lane, case in enumerate(cases[:len(CONTACT_MOMENT_CASES)]):
        witnesses[case] = dict(rows=states[lane].efc_force.tolist(),
                               external=got['cfrc_ext'][lane, scene.body('bar').id].tolist(),
                               local_torques=got['sensordata'][lane, 4:10].reshape(2, 3).tolist())
    return entry, states, got, dict(nenv=nenv, launches=logs, max_bound_ratios=errors, witnesses=witnesses)


def _system():
    scene = mjref.round_model_f32(mj.MjModel.from_xml_string(CONTACT_MOMENT_XML))
    model = loader.put_model(scene).cast(np.float32)
    steps = [step.name for step in plan.build_plan(model).steps]
    assert steps[steps.index(CONTACT_MOMENT_POST) + 1] == OBS
    return scene, model


@pytest.fixture(scope='module')
def system():
    return _system()


@pytest.fixture(scope='module')
def contact_moment_batch(system):
    return _contact_moment_run(*system, 129)


@pytest.mark.parametrize('nenv', [1, 7])
def test_short_batches(system, nenv):
    _contact_moment_run(*system, nenv)


@pytest.mark.parametrize('case', CONTACT_MOMENT_CASES)
def test_contact_moment(system, contact_moment_batch, case):
    scene, _ = system
    entry, states, got, _ = contact_moment_batch
    lane = CONTACT_MOMENT_CASES.index(case)
    bar = scene.body('bar').id
    moment, force = got['cfrc_ext'][lane, bar].reshape(2, 3)
    if case in ('couple', 'reverse', 'turned'):
        assert np.linalg.norm(force) < .001 * np.linalg.norm(states[lane].efc_force)
        assert np.linalg.norm(moment) > 0
        if case == 'reverse':
            np.testing.assert_array_equal(moment, -got['cfrc_ext'][0, bar, :3])
    if case in ('unequal', 'left', 'right', 'mixed', 'moving'):
        assert np.linalg.norm(force) > 0
        assert np.any(got['sensordata'][lane, 1:4])
    if case in ('spin', 'moving'):
        assert np.any(entry.cvel[lane, bar, :3]) and np.any(got['sensordata'][lane, 10:13])
    if case in ('mixed', 'moving'):
        assert np.all(entry.xfrc_applied[lane, bar] != 0)
    if case == 'empty':
        np.testing.assert_array_equal(got['cfrc_ext'][lane], 0)


@pytest.mark.parametrize('fault', ['wrong_origin', 'missing_point', 'both_signs'])
def test_reject_fault_contact_moment(system, contact_moment_batch, fault):
    scene, model = system
    entry, states, good, _ = contact_moment_batch
    lane = CONTACT_MOMENT_CASES.index('unequal')
    if fault == 'wrong_origin':
        entry = entry.replace(site_xpos=entry.site_xpos[:, ::-1].copy())
    elif fault == 'missing_point':
        active = entry.efc_active.copy()
        active[:, make_constraint_layout(model).contact_efc_address[1]] = False
        entry = entry.replace(efc_active=active)
    else:
        entry = entry.replace(contact_geom=entry.contact_geom[..., ::-1].copy())
    bad, _ = _contact_moment_launch(model, entry)
    if fault == 'wrong_origin':
        for name in CONTACT_MOMENT_FIELDS:
            np.testing.assert_array_equal(bad[name], good[name])
    if fault == 'both_signs':
        np.testing.assert_array_equal(bad['cfrc_ext'][lane], -good['cfrc_ext'][lane])
    with pytest.raises(AssertionError, match='site moment' if fault == 'wrong_origin' else 'external'):
        _balance(scene, states[lane], {name: array[lane] for name, array in bad.items()})
    with pytest.raises(AssertionError, match='sensordata'):
        _ratio('forward', 'sensordata', bad['sensordata'][lane, 4:10], states[lane].sensordata[4:10])


RNE_POST_FIELDS = BINDING.writes


def exercise(name, size, fixed=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, size, 110)
    kernel = rne_postconstraint.build(model)
    stats = dict(build_sbuf_bytes_per_partition=kernel.sbuf_peak, live_peak=kernel.live_peak)
    view = _testing.resident_view(model, data)
    compile_neff = _device._compile_neff

    def observe(program, folder):
        compiled = compile_neff(program, folder)
        stats.update(resources(Path(folder)))
        return compiled

    def launch():
        state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
        record = launcher.last_run()
        assert state is view._data and record['executed'] == 'chip'
        assert record['bytes_in'] == record['uploads'] == 0
        events = record['launches']
        assert len(events) == size // 128
        assert all(item['kernel'] == SEGMENT and item['executed'] == 'chip' and item['nenv'] == 128
                   for item in events)
        return [item['seconds'] * 1e6 for item in events]

    with patch.object(_device, '_compile_neff', observe):
        state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
    assert state is view._data and launcher.last_run()['executed'] == 'chip'
    assert kernel.sbuf_allocated == stats['sbuf_bytes_per_partition'], stats
    first = view.read(*RNE_POST_FIELDS)
    launch()
    second = view.read(*RNE_POST_FIELDS)
    expected = numpy_ref.run(model, data)
    bounds = chip_measure.metrics.Tolerances.load().for_model(name)
    for field in RNE_POST_FIELDS:
        assert np.isfinite(first[field]).all()
        assert first[field].tobytes() == second[field].tobytes()
        check = chip_measure.metrics.check_array(field, second[field], getattr(expected, field),
                                                 *bounds.lookup(SEGMENT, field, 'chip'), np.float32)
        assert check.ok, check.line()
    if fixed is not None:
        launch()
        steps = [launch() for _ in range(1000 // (size // 128))]
        times = [value for step in steps for value in step]
        duration = median(times)
        stats.update(nenv=size, launches=len(times), launches_per_step=size // 128, batch_us=steps,
                     median_launch_us=duration, fixed_us=fixed, fixed_fraction=fixed / duration,
                     us_per_env_step=median(map(sum, steps)) / size)
    return stats


def check_run(run, size):
    from neuron_sim.runtime import conv as _conv

    assert run['nenv'] == size and run['launches_per_step'] == size // 128
    steps = run['batch_us']
    assert all(len(step) == size // 128 for step in steps)
    times = [value for step in steps for value in step]
    assert len(times) == run['launches'] == 1000
    assert all(np.isfinite(value) and value > 0 for value in times)
    assert np.isfinite(run['fixed_us']) and run['fixed_us'] > 0
    assert run['median_launch_us'] == median(times)
    assert run['fixed_fraction'] == run['fixed_us'] / median(times)
    assert run['us_per_env_step'] == median(map(sum, steps)) / size
    assert 0 < run['sbuf_bytes_per_partition'] <= run['build_sbuf_bytes_per_partition'] <= _conv.CAPACITY
    counts = run['instructions']
    assert set(counts) == set(ENGINES.values())
    assert all(type(count) is int and count >= 0 for count in counts.values())
    assert counts['Vector'] > 0 and counts['DMA'] > 0


def test_missing_acceleration():
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint

    def omit_qacc(context, model):
        return rne_postconstraint.rne.emit_cacc(context, model, flg_acc=False)

    with patch.object(rne_postconstraint, '_acceleration', omit_qacc), pytest.raises(AssertionError, match='cacc'):
        exercise('humanoid', 128)


def check_measurement(report):
    assert report['segment'] == SEGMENT
    assert (report['nenv'], report['seed']) == (128, 0)
    segment = chip_measure.reference_segment(SEGMENT)
    planned = Counter((name, Path(plan['xml']).name, plan['variant']) for name in MODELS
                      for plan in chip_measure.plans(segment, name, 128, 0))
    cases = report['cases']
    assert Counter((case['model'], case['xml'], case['variant']) for case in cases) == planned
    assert all(case['status'] == 'measured' and case['key'] == SEGMENT for case in cases), cases
    for name in MODELS:
        fields = report['chip'][SEGMENT][name]
        assert set(fields) == set(RNE_POST_FIELDS)
        for field in fields.values():
            assert field['count'] > 0 and field['floor'] > 0
            measured = field['chip_vs_float32']
            for key in ('max_abs', 'max_rel', 'p99_abs', 'p99_rel'):
                assert np.isfinite(measured[key]) and measured[key] >= 0
            assert field['float32'] == field['multiple'] * measured['max_rel']


DIRECT_ENTRY_SEGMENT = BINDING.segment
COUNTS = (4, 128, 129)
DIRECT_ENTRY_TOLS = metrics.Tolerances.load()


def frames(scene, initial, name, count):
    targets = ('box0', 'box1') if name == 'boxstack' else ('hand_left', 'hand_right')
    first, second = (scene.body(target).id for target in targets)
    assert (scene.body_rootid[first] != scene.body_rootid[second]) == (name == 'boxstack')
    assert first not in scene.body_parentid and second not in scene.body_parentid
    free = scene.jnt_qposadr[scene.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    states = []
    for env in range(count):
        group, variant = divmod(env, 4)
        state = copy.copy(initial)
        state.qvel[:] += group * .0001 * np.sin(np.arange(scene.nv) + 1)
        if variant:
            target = second if variant == 2 else first
            state.xfrc_applied[target] += (3 + group / 16, -2, 5, 1, -1, 2)
        if variant == 3:
            state.qpos[free + 2] += 2 * np.arange(1, len(free) + 1)
        mujoco.mj_forward(scene, state)
        mujoco.mj_rnePostConstraint(scene, state)
        assert (state.ncon == 0) == (variant == 3) and not state.warning.number.any()
        states.append(state)
    return states


def check_sources(scene, states, model, entry, tols):
    addresses = make_constraint_layout(model).contact_efc_address
    contact_type = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    bounds = tols.lookup(DIRECT_ENTRY_SEGMENT, 'cfrc_ext', 'float64')
    pairs = 0
    for env, state in enumerate(states):
        slots = slot_of_contact(scene, state, model)
        assert np.all(slots >= 0) and len(np.unique(slots)) == state.ncon
        np.testing.assert_array_equal(entry.contact_geom[env, slots], state.contact.geom)
        np.testing.assert_array_equal(entry.efc_active[env].sum(), state.nefc)
        origins = state.subtree_com[scene.body_rootid]
        force, torque = np.split(state.xfrc_applied, 2, axis=1)
        external = np.column_stack((torque + np.cross(state.xipos - origins, force), force))
        external[0] = 0
        for index, slot in enumerate(slots):
            contact = state.contact[index]
            start = contact.efc_address
            rows = np.flatnonzero((state.efc_id == index) & (state.efc_type >= contact_type))
            assert start >= 0 and len(rows) and rows[0] == start
            dest = addresses[slot] + rows - start
            assert entry.efc_active[env, dest].all()
            np.testing.assert_array_equal(entry.efc_force[env, dest], state.efc_force[rows].astype(np.float32))
            local = np.empty(6)
            mujoco.mj_contactForce(scene, state, index, local)
            linear, angular = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
            bodies = scene.geom_bodyid[contact.geom]
            if bodies.all() and np.any(linear):
                pairs += 1
            for body, sign in zip(bodies, (-1, 1), strict=True):
                if body:
                    external[body, :3] += sign * (angular + np.cross(contact.pos - origins[body], linear))
                    external[body, 3:] += sign * linear
        check = metrics.check_array('cfrc_ext', external[None], state.cfrc_ext[None], *bounds, np.float64)
        assert check.ok, check.line()
    return pairs


def compare(tols, field, actual, expected, segment=DIRECT_ENTRY_SEGMENT, enforce=True):
    bounds = tols.lookup(segment, field, 'chip')
    result = metrics.check_array(field, actual, expected, *bounds, np.float32)
    if enforce:
        assert result.ok, result.line()
    return dict(max_abs=float(np.max(abs(actual.astype(float) - expected))), ratio=float(result.err / result.tol))


def execute(model, entry, program, repeats=5):
    from neuron_sim.runtime import conv as _conv, device as _device

    transfers = dict(bytes_in=0, uploads=0)
    start = perf_counter()
    resident = _device.upload(model, entry, transfers)
    batches = [min(128, entry.nenv - offset) for offset in range(0, entry.nenv, 128)]
    for name in program.input_names:
        for index in range(len(batches)):
            _device._input(resident, name, index, transfers)
    transfers['seconds'] = perf_counter() - start
    assert transfers['uploads'] > 0 and transfers['bytes_in'] > 0
    for name in program.input_names:
        np.testing.assert_array_equal(_device.read_field(resident, name), getattr(entry, name))
    times, launches = [], []
    for iteration in range(repeats + 1):
        start = perf_counter()
        result = launcher.run_segment(model, resident, DIRECT_ENTRY_SEGMENT, device='trn')
        elapsed = perf_counter() - start
        record = launcher.last_run()
        assert result is resident and record['executed'] == 'chip'
        assert record['uploads'] == record['bytes_in'] == 0
        assert [item['nenv'] for item in record['launches']] == batches
        assert 0 < program.sbuf_allocated <= _conv.CAPACITY
        assert _device.last_allocations() == [dict(kernel=DIRECT_ENTRY_SEGMENT, nenv=size,
                                                   sbuf_allocated=program.sbuf_allocated) for size in batches]
        for item in record['launches']:
            assert item['executed'] == 'chip' and item['kernel'] == DIRECT_ENTRY_SEGMENT and item['seconds'] > 0
        if iteration:
            times.append(elapsed)
            launches.append([item['seconds'] for item in record['launches']])
        else:
            first = {name: _device.read_field(result, name) for name in BINDING.writes}
    assert resident.written == set(BINDING.writes)
    actual = {name: _device.read_field(result, name) for name in BINDING.writes}
    for name, value in actual.items():
        assert value.tobytes() == first[name].tobytes()
    return actual, dict(input_load=transfers, batches=batches, segment_uploads=record['uploads'],
                        segment_bytes_in=record['bytes_in'], seconds=times, launch_seconds=launches,
                        median_seconds=median(times), best_env_per_second=entry.nenv / min(times),
                        sbuf_allocated=program.sbuf_allocated, sbuf_peak=record['sbuf_peak'],
                        instructions=record['instructions'])


def direct_entry_exercise(recipe, count):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel

    name = Path(recipe.xml).stem
    scene, initial = rebuild(recipe)
    model = loader.put_model(scene).cast(np.float32)
    program = kernel.build(model)
    assert kernel.BINDING is numpy_ref.BINDING is BINDING and program.writes == BINDING.writes
    states = frames(scene, initial, name, count)
    entry = loader.put_data(scene, states, model, np.float32)
    entry = entry.replace(**{field: np.full_like(getattr(entry, field), np.nan) for field in BINDING.writes})
    tols = DIRECT_ENTRY_TOLS.for_model(name)
    pairs = check_sources(scene, states, model, entry, tols)
    assert name != 'boxstack' or pairs > 0
    reference = {field: np.stack([getattr(state, field) for state in states]) for field in (*BINDING.writes, 'qacc')}
    np.testing.assert_array_equal(entry.qacc, reference['qacc'].astype(np.float32))
    assert np.any(entry.qacc != entry.qacc_smooth)
    increment = np.empty((1, scene.nv))
    mujoco.mj_solveM(scene, states[0], increment, states[0].qfrc_constraint[None])
    alternate = (states[0].qacc_smooth + increment).astype(np.float32)
    gap = float(abs(entry.qacc[:1] - alternate).max())
    if name == 'humanoid':
        assert compare(tols, 'qacc', alternate, reference['qacc'][:1], 'forward', False)['ratio'] > 1
    expected = numpy_ref.run(model, entry)
    actual, timing = execute(model, entry, program)
    replay, independent = {}, {'qacc': compare(tols, 'qacc', entry.qacc, reference['qacc'], 'forward')}
    for field in BINDING.writes:
        replay[field] = compare(tols, field, actual[field], getattr(expected, field))
        has_row = any(tols._entry('forward', field, section) is not None for section in ('segments', 'chip'))
        independent[field] = dict(enforced=has_row, **compare(tols, field, actual[field], reference[field],
                                                              'forward' if has_row else DIRECT_ENTRY_SEGMENT,
                                                              has_row))
    inputs = {field: getattr(entry, field) for field in _FIELDS}
    inputs['cfrc_ext'] = actual['cfrc_ext']
    (forward, net, backward), _ = _reference(scene, inputs)
    scans = {field: compare(tols, field, actual[field], value)
             for field, value in [('cacc', forward), ('cfrc_int', backward)]}
    digest = hashlib.sha256(b''.join(getattr(entry, field).tobytes() for field in program.input_names))
    report = dict(model=name, recipe=recipe.label(), nenv=count, input_sha256=digest.hexdigest(),
                  active_rows=int(entry.efc_active.sum()), first_env_force_reconstruction_gap=gap,
                  loaded_body_pairs=pairs, level3=dict(replay=replay, independent_c=independent, scans=scans),
                  level4=timing)
    return report, model, entry, actual, net


@pytest.fixture(scope='module', params=DIRECT_ENTRY_CASES, ids=lambda recipe: recipe.label())
def cases(request):
    return {count: direct_entry_exercise(request.param, count) for count in COUNTS}


@pytest.mark.parametrize('fault', ['reference', 'tail', 'parent', 'endpoints'])
def test_reject_fault_direct_entry(cases, fault):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel

    report, model, entry, actual, net = cases[129 if fault == 'tail' else 4]
    field = 'cfrc_ext'
    if fault == 'parent':
        field = 'cfrc_int'
        wrong = net.copy()
        wrong[:, 0] = 0
        for child in reversed(range(1, model.nbody)):
            parent = model.body_parentid[child]
            wrong[:, child] += wrong[:, parent]
    else:
        if fault == 'reference':
            broken = entry.replace(xipos=np.zeros_like(entry.xipos))
        elif fault == 'endpoints':
            broken = entry.replace(contact_geom=entry.contact_geom[..., ::-1].copy())
        else:
            field = 'cacc'
            qacc = entry.qacc.copy()
            qacc[-1] = qacc[0]
            broken = entry.replace(qacc=qacc)
        outputs, _ = execute(model, broken, kernel.build(model), repeats=1)
        wrong = outputs[field]
        if fault == 'tail':
            np.testing.assert_array_equal(wrong[:-1], actual[field][:-1])
    error = compare(DIRECT_ENTRY_TOLS.for_model(report['model']), field, wrong, actual[field], enforce=False)
    assert np.isfinite(error['ratio']) and error['ratio'] > 1, (fault, error)
