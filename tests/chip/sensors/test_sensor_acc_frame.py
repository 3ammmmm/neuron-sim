"""Resident post-constraint acceleration and site observations on Trainium.

Two moving-body mounts observing one prescribed, eccentric subtree load.
Separate site acceleration terms on a single free body on Trainium.
Same-site reaction pair under prescribed changes of load line and free couple.
Replay both resident leaves after the observation, independently of the C trajectory.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.types import Data
from tests.solver.postconstraint.test_rne_site_acceleration_observation import FRAME, POST, TOLS, kernel_compare, runner
from tests.support import fixtures as testing

pytestmark = pytest.mark.chip

SITES = ('center', 'plus', 'minus', 'mount')


def _model():
    sensors = ''.join(f'''<framelinacc name="world_{site}" objtype="site" objname="{site}"/>
        <accelerometer name="local_{site}" site="{site}"/>
        <frameangacc name="angular_{site}" objtype="site" objname="{site}"/>''' for site in SITES)
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity=".25 -.5 -3"/>
      <worldbody><body name="base"><freejoint/>
        <inertial pos="0 0 0" mass="3" diaginertia=".5 .6 .7"/>
        <site name="center"/>
        <site name="plus" pos=".375 -.25 .125" euler="31 15 -44"/>
        <site name="minus" pos="-.375 .25 -.125" euler="-12 38 27"/>
        <body name="child" pos=".125 0 0" euler="0 0 32">
          <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
          <site name="mount" pos="-.25 .125 .25" euler="22 -30 18"/>
        </body>
      </body></worldbody><sensor><clock name="guard"/>{sensors}</sensor></mujoco>''')


def _source(mjm, index, phase):
    data = mujoco.MjData(mjm)
    scale = 1 + index / 2048
    axis = np.array([1., -2., 2.]) / 3
    angle = (.93 if phase == 'pose' else -.42) + index / 1536
    mujoco.mju_axisAngle2Quat(data.qpos[3:], axis, angle)
    if phase in ('spin', 'reverse', 'base', 'child', 'pose'):
        data.qvel[5] = (-1 if phase == 'reverse' else 1) * scale
    if phase == 'torque':
        data.xfrc_applied[1, 3:] = np.array([.5, -.375, .25]) * scale
    if phase in ('base', 'child', 'pose'):
        data.qvel[3:5] = (.375, -.625)
        body = 1 if phase == 'base' else 2
        data.xfrc_applied[body] = np.array([1., -2., .75, .25, -.5, .375]) * scale
    if phase == 'supported':
        data.xfrc_applied[:, :3] = -mjm.body_mass[:, None] * mjm.opt.gravity
    mujoco.mj_forward(mjm, data)
    mujoco.mj_rnePostConstraint(mjm, data)
    mujoco.mj_sensorAcc(mjm, data)
    assert data.flg_rnepost and not data.warning.number.any()
    return data


def _case(mjm, sources, segment):
    seg = runner.seglib.get(segment)
    expected = [{'dense': {name: getattr(data, name).copy() for name in seg.writes}} for data in sources]
    return runner.Case(seg, segment, 'offset_site_acceleration', 'offset.xml', None, len(sources), 0, 0, 1,
                       mjm, mjm, [], expected, {})


def _check(case, actual, numpy_ref, ratios, errors):
    got = {name: actual[name] for name in case.seg.writes}
    replay = {name: getattr(numpy_ref, name) for name in got}
    checks = runner.compare(case, got, TOLS, 'float32', 'float32')
    checks += kernel_compare.kernel_vs_reference(case, got, replay, TOLS, 'chip')
    assert len(checks) == 2 * len(got)
    for check in checks:
        assert check.ok and check.n, check.line()
        ratios[check.field] = max(ratios.get(check.field, 0.), float(check.err / check.tol))
    for name, value in got.items():
        reference = np.stack([source['dense'][name] for source in case.expected])
        if case.seg.index:
            indices = case.seg.index(case.mjm_r)[name]
            value, reference = value[:, indices], reference[:, indices]
        errors[name] = max(errors.get(name, 0.), float(np.max(np.abs(value - reference))))
        ratios['bound:' + name] = max(ratios.get('bound:' + name, 0.), _close(value, reference))


def _launch(model, state):
    times = {}
    for segment in (POST, FRAME):
        assert launcher.run_segment(model, state, segment, device='trn') is state
        record = launcher.last_run()
        assert record['executed'] == 'chip' and not record['uploads']
        events = record['launches']
        assert [event['nenv'] for event in events] == [128] * (state.nenv // 128)
        assert all(event['kernel'] == segment and event['executed'] == 'chip' for event in events)
        times[segment] = sum(event['seconds'] for event in events)
    return times


def _observe(mjm, sources, actual, case):
    rotation = np.stack([data.xmat[1] for data in sources]).reshape(-1, 3, 3)
    qacc = np.stack([data.qacc for data in sources])
    alpha = np.einsum('eij,ej->ei', rotation, qacc[:, 3:])
    omega = np.einsum('eij,ej->ei', rotation, np.stack([data.qvel[3:] for data in sources]))
    origin = qacc[:, :3] - mjm.opt.gravity
    sites = {}
    for site in SITES:
        offset = np.stack([data.site(site).xpos - data.xpos[1] for data in sources])
        axes = np.stack([data.site(site).xmat for data in sources]).reshape(-1, 3, 3)
        radial = np.cross(omega, np.cross(omega, offset))
        tangent = np.cross(alpha, offset)
        readings = {}
        for kind in ('world', 'local', 'angular'):
            start = mjm.sensor(f'{kind}_{site}').adr[0]
            readings[kind] = actual['sensordata'][:, start:start + 3]
        sites[site] = SimpleNamespace(**readings, radial=radial, tangent=tangent, axes=axes)
    return SimpleNamespace(**sites, actual=actual, case=case, origin=origin, alpha=alpha)


@pytest.fixture(scope='module', params=[128, 1024])
def frames(request):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    OUTPUTS = (*rne_postconstraint.BINDING.writes, 'sensordata')
    nenv = request.param
    mjm = _model()
    model = loader.put_model(mjm).cast(np.float32)
    inputs = set(rne_postconstraint.build(model).input_names + sensor_acc_frame.build(model).input_names) - set(OUTPUTS)
    view = None
    results, ratios, errors = {}, {}, {}
    guard = -1 - np.arange(nenv, dtype=np.float32)
    for phase in ('spin', 'reverse', 'torque', 'base', 'child', 'pose', 'supported', 'fall', 'repeat'):
        sources = [_source(mjm, index, 'spin' if phase == 'repeat' else phase) for index in range(nenv)]
        entry = loader.put_data(mjm, sources, model, np.float32)
        for name in OUTPUTS:
            getattr(entry, name).fill(np.nan)
        entry.sensordata[:, 0] = guard
        if view is None:
            view = _testing.resident_view(model, entry)
        else:
            for name in sorted(inputs):
                _device.write(view._data, name, np.arange(nenv), getattr(entry, name), view._recorder)
        _launch(model, view._data)
        actual = view.read(*OUTPUTS)
        assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in actual.values())
        np.testing.assert_array_equal(actual['sensordata'][:, 0], guard)
        post = launcher.run_segment(model, entry, POST, device='reference')
        numpy_ref = launcher.run_segment(model, post, FRAME, device='reference')
        _check(_case(mjm, sources, POST), actual, post, ratios, errors)
        case = _case(mjm, sources, FRAME)
        _check(case, actual, numpy_ref, ratios, errors)
        results[phase] = _observe(mjm, sources, actual, case)
    _launch(model, view._data)
    for name, value in view.read(*OUTPUTS).items():
        assert value.tobytes() == results['spin'].actual[name].tobytes(), name
    samples = [_launch(model, view._data) for _ in range(1000)]
    for name, value in view.read(*OUTPUTS).items():
        assert value.tobytes() == results['spin'].actual[name].tobytes(), name
    medians = {key: float(np.median([item[key] for item in samples]) * 1e6) for key in (POST, FRAME)}
    medians['chain'] = float(np.median([sum(item.values()) for item in samples]) * 1e6)
    return SimpleNamespace(**results, gravity=mjm.opt.gravity, all=list(results.values()))


def _close(actual, expected):
    ratio = np.abs(actual - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1, ratio.max()
    return float(ratio.max())


@pytest.mark.parametrize('site', SITES)
def test_rigid_motion(frames, site):
    for frame in frames.all:
        reading = getattr(frame, site)
        expected = frame.origin + reading.tangent + reading.radial
        _close(reading.angular, frame.alpha)
        _close(reading.world, expected)
        _close(reading.local, np.einsum('eji,ej->ei', reading.axes, expected))


def test_rotation_signs(frames):
    _close(frames.spin.plus.world, frames.reverse.plus.world)
    _close(frames.spin.alpha, 0.)
    _close(frames.torque.plus.radial, 0.)
    assert np.all(np.linalg.norm(frames.spin.plus.radial, axis=1) > 0)
    assert np.all(np.linalg.norm(frames.torque.plus.tangent, axis=1) > 0)
    for frame in frames.all:
        _close((frame.plus.world + frame.minus.world) / 2, frame.origin)


def test_gravity(frames):
    for site in SITES:
        _close(getattr(frames.fall, site).world, 0.)
        _close(getattr(frames.supported, site).world, -frames.gravity)


def test_load_source_and_mount(frames):
    for frame, loaded, unloaded in ((frames.base, 1, 2), (frames.child, 2, 1)):
        external = frame.actual['cfrc_ext']
        np.testing.assert_array_equal(external[:, unloaded], 0.)
        assert np.all(np.linalg.norm(external[:, loaded], axis=1) > 0)
        assert np.all(np.any(frame.mount.world != frame.plus.world, axis=1))
    assert np.all(np.any(frames.base.mount.world != frames.child.mount.world, axis=1))


def test_restored_frame(frames):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    OUTPUTS = (*rne_postconstraint.BINDING.writes, 'sensordata')
    for name in OUTPUTS:
        assert frames.repeat.actual[name].tobytes() == frames.spin.actual[name].tobytes(), name


@pytest.mark.parametrize('fault', ['no_radial', 'no_tangent', 'reverse_offset', 'old_axes'])
def test_reject_fault(frames, fault):
    frame = frames.pose
    wrong = frame.actual['sensordata'].copy()
    sensor = 'local_plus' if fault == 'old_axes' else 'world_plus'
    start = frame.case.mjm_r.sensor(sensor).adr[0]
    wrong[:, start:start + 3] = {
        'no_radial': frame.plus.world - frame.plus.radial,
        'no_tangent': frame.plus.world - frame.plus.tangent,
        'reverse_offset': frame.minus.world,
        'old_axes': np.einsum('eji,ej->ei', frames.child.plus.axes, frame.plus.world),
    }[fault]
    check, = runner.compare(frame.case, {'sensordata': wrong}, TOLS, 'float32', 'float32')
    assert not check.ok and check.kind == 'value' and check.err > check.tol, check.line()


XML = '''<mujoco>
  <option gravity="0 0 0"/>
  <default><geom size=".125" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="slide"><joint type="slide" axis="1 0 0"/><geom/>
      <site name="a" pos=".125 -.25 .125" quat="{axes}"/>
      <site name="b" pos=".625 0 -.125" quat=".5 .5 .5 .5"/>
      <body name="pad" pos=".5 .25 .25"><geom/></body>
    </body>
  </worldbody>
  <sensor><force site="a"/><torque site="a"/><force site="b"/><torque site="b"/></sensor>
</mujoco>'''


def _snapshot(scene, lane, case):
    state = mujoco.MjData(scene)
    state.qpos[0] = (lane % 11) / 16
    mujoco.mj_forward(scene, state)
    assert state.nefc == 0 and not state.qacc.any()
    phase = lane / 128
    force = np.array([4 + phase, -2 + 2 * phase, 3 - phase])
    arm = np.array([phase, .25 - phase, -.125 + phase / 2])
    couple = np.array([1 - phase, 2 + phase, -3 - phase])
    if case == 'collinear':
        force = (1 + phase) * np.array([2, 1, -1])
    if case in ('couple', 'zero'):
        force[:] = 0
    if case in ('zero', 'collinear', 'force'):
        couple[:] = 0
    if case == 'tail' and lane == 128:
        force += [-8, 4, 2]
        arm += [.25, -.5, 1]
        couple += [4, 1, -2]
    pad = scene.body('pad').id
    state.xfrc_applied[pad, :3] = force
    state.xfrc_applied[pad, 3:] = couple + np.cross(arm, force)
    mujoco.mj_rnePostConstraint(scene, state)
    mujoco.mj_sensorAcc(scene, state)
    point = state.xipos[pad] + arm
    moments = -couple - np.cross(point - state.site_xpos, force)
    return state, moments


def _dual_site_wrench_launch(model, data, segment, report):
    from neuron_sim.runtime import conv as _conv
    resident = launcher.run_segment(model, data, segment, device='trn')
    record = launcher.last_run()
    assert record['executed'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == report['batch_valid']
    for item in launches:
        assert item['kernel'] == segment and item['executed'] == 'chip'
        assert item['seconds'] > 0 and item['sbuf_peak'] <= _conv.CAPACITY
    report[segment] = [item['seconds'] for item in launches]
    return resident


@pytest.fixture(scope='module')
def setup():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference.kernel_compare import metrics

        bounds = metrics.Tolerances.load().for_model('*')

        def score(name, got, want):
            segment = FRAME if name == 'sensordata' else POST
            limits = bounds.lookup(segment, name, 'float32')
            return metrics.check_array(name, got, want, *limits, np.float32)

        scene = mujoco.MjModel.from_xml_string(XML.format(axes='1 0 0 0'))
        np.testing.assert_array_equal(scene.site_bodyid, [1, 1])
        assert scene.body_dofnum[1] == 1 and scene.body_parentid[2] == 1
        model = loader.put_model(scene)
        yield scene, model, score


def _run(setup, case, nenv=129):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    FIELDS = (*rne_postconstraint.BINDING.writes, 'sensordata')
    scene, model, score = setup
    states, moments = zip(*(_snapshot(scene, lane, case) for lane in range(nenv)), strict=True)
    reference = {name: np.stack([getattr(state, name) for state in states]) for name in FIELDS}
    entry = loader.put_data(scene, states, model, np.float32)
    data = entry.replace(**{name: np.full_like(getattr(entry, name), np.nan) for name in FIELDS})
    report = dict(case=case, nenv=nenv, batch_valid=[min(128, nenv - start) for start in range(0, nenv, 128)])
    resident = _dual_site_wrench_launch(model, data, POST, report)
    assert _dual_site_wrench_launch(model, resident, FRAME, report) is resident
    actual = _testing.resident_view(model, resident).read(*FIELDS)
    numpy_ref = launcher.run_segment(model, data, POST, device='reference')
    numpy_ref = launcher.run_segment(model, numpy_ref, FRAME, device='reference')
    errors = {}
    for name, want in reference.items():
        got = actual[name]
        result = score(name, got, want)
        assert result.ok and result.n == want.size, result.line()
        segment = FRAME if name == 'sensordata' else POST
        _testing.assert_kernel_fields(segment, '*', {name: got}, {name: getattr(numpy_ref, name)})
        errors[name] = float(abs(got - want).max())
    np.testing.assert_array_equal(actual['cfrc_int'][:, 1], -actual['cfrc_ext'][:, 2])
    local = actual['sensordata'].reshape(nenv, 2, 2, 3)
    axes = np.stack([state.site_xmat for state in states]).reshape(nenv, 2, 3, 3)
    world = local @ axes.swapaxes(-1, -2)
    force, torque = world[:, :, 0], world[:, :, 1]
    applied = data.xfrc_applied[:, 2, :3]
    np.testing.assert_array_equal(force[:, 0], -applied)
    np.testing.assert_array_equal(force[:, 1], -applied)
    np.testing.assert_array_equal(torque, moments)
    shift = np.cross(data.site_xpos[:, 1] - data.site_xpos[:, 0], applied)
    np.testing.assert_array_equal(torque[:, 1] - torque[:, 0], shift)
    report.update(max_abs=errors, max_shift=float(abs(shift).max()))
    return actual, world, shift, data, reference['sensordata']


@pytest.fixture(scope='module')
def mixed(setup):
    return _run(setup, 'mixed')


@pytest.mark.parametrize('case', ['zero', 'couple', 'collinear', 'force', 'mixed'])
def test_reference_shift(setup, mixed, case):
    _, world, shift, _, _ = mixed if case == 'mixed' else _run(setup, case)
    if case in ('zero', 'couple', 'collinear'):
        np.testing.assert_array_equal(shift, 0)
    else:
        assert np.all(np.any(shift != 0, axis=1))
    if case == 'zero':
        np.testing.assert_array_equal(world, 0)
    elif case == 'couple':
        np.testing.assert_array_equal(world[:, :, 0], 0)
        assert np.all(np.any(world[:, :, 1] != 0, axis=-1))
    else:
        assert np.all(np.any(world[:, :, 0] != 0, axis=-1))


def test_tail(setup, mixed):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    FIELDS = (*rne_postconstraint.BINDING.writes, 'sensordata')
    changed = _run(setup, 'tail')[0]
    for name in FIELDS:
        assert changed[name][:-1].tobytes() == mixed[0][name][:-1].tobytes()
    delta = changed['sensordata'][-1] - mixed[0]['sensordata'][-1]
    assert np.all(np.any(delta.reshape(4, 3) != 0, axis=1))


@pytest.mark.parametrize('nenv', [1, 7])
def test_local_rotation(setup, mixed, nenv):
    scene = mujoco.MjModel.from_xml_string(XML.format(axes='.5 -.5 -.5 -.5'))
    actual, world, *_ = _run((scene, loader.put_model(scene), setup[2]), 'rotated', nenv)
    np.testing.assert_array_equal(world, mixed[1][:nenv])
    before = mixed[0]['sensordata'][:nenv]
    assert np.all(np.any(actual['sensordata'][:, :6] != before[:, :6], axis=1))
    np.testing.assert_array_equal(actual['sensordata'][:, 6:], before[:, 6:])


@pytest.mark.parametrize('fault', ['omit_shift', 'swap_axes'])
def test_reject_fault_dual_site_wrench(setup, mixed, fault):
    from tests.support import kernel_contract_checks as _testing
    _, model, score = setup
    actual, _, _, data, want = mixed
    entry = data.replace(cfrc_int=actual['cfrc_int'])
    if fault == 'omit_shift':
        entry = entry.replace(site_xpos=np.repeat(data.site_xpos[:, :1], 2, axis=1))
    else:
        entry = entry.replace(site_xmat=data.site_xmat[:, ::-1].copy())
    report = dict(case=fault, nenv=data.nenv, batch_valid=[128, 1])
    resident = _dual_site_wrench_launch(model, entry, FRAME, report)
    bad = _testing.resident_view(model, resident).read('sensordata')['sensordata']
    assert np.isfinite(bad).all()
    if fault == 'omit_shift':
        np.testing.assert_array_equal(bad[:, :9], actual['sensordata'][:, :9])
    result = score('sensordata', bad, want)
    assert not result.ok and result.err > result.tol, result.line()
    report.update(scaled_error=float(result.err), tolerance=float(result.tol))


SEGMENT = 'sensor_acc_frame'
PHASES = ('spin', 'torque', 'mixed', 'translation', 'translated_mixed')
MOUNTS = (('0 0 0', '0 0 0', '0 0 0'), ('15 33 -21', '47 -23 62', '-31 54 17'))
ROWS = 27


def _site_acceleration_model(angles):
    offsets = ('0 0 0', '.375 -.25 .125', '-.125 .25 .5')
    sites = ''.join(f'<site name="s{index}" pos="{offset}" euler="{angles[index]}"/>'
                    for index, offset in enumerate(offsets))
    sensors = ''.join(f'<framelinacc objtype="site" objname="s{index}"/><accelerometer site="s{index}"/>'
                      for index in range(3))
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body><freejoint/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>{sites}
      </body></worldbody><sensor>{sensors}</sensor></mujoco>''')


def _site_acceleration_source(mjm, phase, row):
    data = mujoco.MjData(mjm)
    scale = 1 + row / 64
    data.qpos[:3] = (.25, -.125, row / 128)
    mujoco.mju_axisAngle2Quat(data.qpos[3:], np.array([2., 1., -2.]) / 3, row / 24 - .45)
    if phase in ('spin', 'mixed', 'translated_mixed'):
        data.qvel[3:] = np.array([.75, -.5, 1.]) * scale * (-1) ** row
    if phase in ('torque', 'mixed', 'translated_mixed'):
        data.qfrc_applied[3:] = np.array([-.25, .875, .5]) * scale
    if phase in ('translation', 'translated_mixed'):
        data.qvel[:3] = (.25, -.5, .125)
        data.qfrc_applied[:3] = np.array([1., -1.5, .75]) * scale
    mujoco.mj_forward(mjm, data)
    mujoco.mj_sensorAcc(mjm, data)
    assert data.flg_rnepost and not data.warning.number.any()
    return data


def _fields(got, want):
    testing.assert_fields({'sensordata': got}, {'sensordata': want}, SEGMENT, dtype=np.float32)


def _ratio(actual, reference):
    error = np.abs(actual - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
    assert error.max() <= 1, error.max()
    return float(error.max())


def _site_acceleration_observe(mjm, states, actual, reference):
    body = np.stack([state.xmat[1] for state in states]).reshape(-1, 3, 3)
    axes = np.stack([state.site_xmat for state in states]).reshape(-1, 3, 3, 3)
    offset = np.einsum('nij,sj->nsi', body, mjm.site_pos)
    omega = np.einsum('nij,nj->ni', body, np.stack([state.qvel[3:] for state in states]))[:, None]
    alpha = np.einsum('nij,nj->ni', body, np.stack([state.qacc[3:] for state in states]))[:, None]
    origin = np.stack([state.qacc[:3] for state in states])[:, None]
    radial = np.cross(omega, np.cross(omega, offset))
    tangent = np.cross(alpha, offset)
    world, local = actual.reshape(-1, 3, 2, 3).transpose(2, 0, 1, 3)
    expected = origin + tangent + radial
    ratios = dict(world=_ratio(world, expected), local=_ratio(local, np.einsum('nsji,nsj->nsi', axes, expected)),
                  delta=_ratio(world - world[:, :1], radial + tangent), sensor=_ratio(actual, reference))
    return SimpleNamespace(actual=actual, reference=reference, axes=axes, world=world, local=local,
                           radial=radial, tangent=tangent, origin=origin, ratios=ratios)


@pytest.fixture(scope='module', params=MOUNTS, ids=['aligned', 'rotated'])
def site_acceleration_frames(request):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    mjm = _site_acceleration_model(request.param)
    model = loader.put_model(mjm)
    states = [_site_acceleration_source(mjm, phase, row) for phase in PHASES for row in range(ROWS)]
    reference = np.stack([state.sensordata for state in states])
    data = loader.put_data(mjm, states, model, dtype=np.float32)
    data.sensordata.fill(np.nan)
    view = _testing.resident_view(model, data)
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        assert launcher.run_segment(model, view._data, SEGMENT, device='trn') is view._data
        launches = launcher.last_run()['launches']
        assert execute.call_count == len(launches) == 2
        assert all(event['executed'] == 'chip' and event['kernel'] == SEGMENT for event in launches)
        batches = [event['nenv'] for event in launches]
        assert batches == [128, len(states) - 128]
    actual = view.read('sensordata')['sensordata']
    _fields(actual, reference)
    kernel = sensor_acc_frame.build(model)
    results = {}
    measurements = {}
    for index, phase in enumerate(PHASES):
        rows = slice(index * ROWS, (index + 1) * ROWS)
        frame = _site_acceleration_observe(mjm, states[rows], actual[rows], reference[rows])
        results[phase] = frame
        measurements[phase] = dict(max_abs_C=float(np.max(np.abs(frame.actual - frame.reference))),
                                   max_bound_ratio=frame.ratios, first_row=frame.actual[0].tolist())
    report = dict(angles_deg=request.param, batches=batches, instructions=kernel.instructions,
                  sbuf_bytes=kernel.sbuf_peak, phases=measurements)
    return SimpleNamespace(**results, report=report)


@pytest.mark.parametrize('phase', PHASES)
def test_site_motion(site_acceleration_frames, phase):
    frame = getattr(site_acceleration_frames, phase)
    _fields(frame.actual, frame.reference)
    for term, active in ((frame.radial, ('spin', 'mixed', 'translated_mixed')),
                         (frame.tangent, ('torque', 'mixed', 'translated_mixed')),
                         (frame.origin, ('translation', 'translated_mixed'))):
        if phase in active:
            assert np.all(np.linalg.norm(term[:, -2:], axis=-1) > 0)
        else:
            _ratio(term, 0.)


def test_isolate_terms(site_acceleration_frames):
    mixed = site_acceleration_frames.mixed.world.astype(np.float64)
    _ratio(mixed - site_acceleration_frames.spin.world, site_acceleration_frames.mixed.tangent)
    _ratio(mixed - site_acceleration_frames.torque.world, site_acceleration_frames.mixed.radial)
    _ratio(site_acceleration_frames.translated_mixed.world - mixed, site_acceleration_frames.translation.origin)
    _ratio(site_acceleration_frames.translated_mixed.local.astype(np.float64) - site_acceleration_frames.mixed.local,
           site_acceleration_frames.translation.local)


@pytest.mark.parametrize('fault', ['omit_radial', 'omit_tangent', 'inverse_mount', 'broadcast_center'])
def test_reject_fault_site_acceleration(site_acceleration_frames, fault):
    frame = site_acceleration_frames.translated_mixed
    wrong = frame.actual.copy().reshape(-1, 3, 2, 3)
    if fault == 'inverse_mount':
        wrong[:, 1, 1] = np.einsum('nij,nj->ni', frame.axes[:, 1], frame.world[:, 1])
    elif fault == 'broadcast_center':
        wrong[:, 2, 0] = frame.world[:, 0]
    else:
        term = frame.radial if fault == 'omit_radial' else frame.tangent
        wrong[:, 1, 0] -= term[:, 1]
    with pytest.raises(AssertionError, match='sensordata: .* > '):
        _fields(wrong.reshape(frame.actual.shape), frame.reference)


FORCE, TORQUE = slice(1, 4), slice(4, 7)
SHIFT = np.array([.5, -.25, .125])
COUPLE = np.array([-1.5, .75, 2.25])
FORCE_TORQUE_PAIR_XML = '''<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="carriage">
      <joint name="rail" type="slide" axis="1 0 0"/>
      <geom size=".0625" mass="1"/>
      <site name="mount" pos="-.25 .375 .125" quat=".5 .5 -.5 .5"/>
      <body name="load" pos=".5 -.25 .375"><geom size=".0625" mass="1"/></body>
    </body>
  </worldbody>
  <sensor>
    <jointpos joint="rail"/><force site="mount"/><torque site="mount"/>
    <framepos objtype="site" objname="mount"/>
  </sensor>
</mujoco>'''


def _force_torque_pair_snapshot(scene, lane, frame):
    state = mujoco.MjData(scene)
    state.qpos[0] = (lane % 13 + 1) / 16
    mujoco.mj_forward(scene, state)
    assert not state.nefc and not state.qacc.any()
    phase = lane / 128
    force = np.array([3 + phase, 2 - phase, -4 - phase])
    arm = np.array([.125, -.5, phase / 4])
    couple = np.zeros(3)
    if frame == 'unloaded':
        force.fill(0)
    if frame in ('shifted', 'couple'):
        arm += SHIFT
    if frame == 'couple':
        couple += COUPLE
    load = scene.body('load').id
    state.xfrc_applied[load] = np.r_[force, np.cross(arm, force) + couple]
    mujoco.mj_rnePostConstraint(scene, state)
    mujoco.mj_sensorAcc(scene, state)
    lever = state.xipos[load] + arm - state.site_xpos[0]
    return state, -np.cross(lever, force) - couple


@pytest.fixture(scope='module')
def force_torque_pair_setup():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference.kernel_compare import metrics

        bounds = metrics.Tolerances.load().for_model('*')

        def score(name, got, want):
            segment = FRAME if name == 'sensordata' else POST
            limits = bounds.lookup(segment, name, 'float32')
            return metrics.check_array(name, got, want, *limits, np.float32)

        scene = mujoco.MjModel.from_xml_string(FORCE_TORQUE_PAIR_XML)
        np.testing.assert_array_equal(scene.sensor_adr, [0, 1, 4, 7])
        np.testing.assert_array_equal(scene.sensor_objid[1:3], [0, 0])
        model = loader.put_model(scene)
        yield scene, model, score


def _chip(model, data, segment, report):
    from neuron_sim.runtime import conv as _conv
    result = launcher.run_segment(model, data, segment, device='trn')
    record = launcher.last_run()
    assert record['executed'] == 'chip'
    launches = record['launches']
    assert [batch['nenv'] for batch in launches] == report['batch_valid']
    for batch in launches:
        assert batch['executed'] == 'chip' and batch['kernel'] == segment
        assert batch['seconds'] > 0 and batch['sbuf_peak'] <= _conv.CAPACITY
    report[segment] = [batch['seconds'] for batch in launches]
    return result


@dataclass
class Frame:
    world: np.ndarray
    readings: np.ndarray
    reference: np.ndarray
    entry: Data
    internal: np.ndarray


def _force_torque_pair_run(setup, frame, nenv, previous=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    FIELDS = (*rne_postconstraint.BINDING.writes, 'sensordata')
    scene, model, score = setup
    states, moments = zip(*(_force_torque_pair_snapshot(scene, lane, frame) for lane in range(nenv)), strict=True)
    reference = {name: np.stack([getattr(state, name) for state in states]) for name in FIELDS}
    entry = loader.put_data(scene, states, model, np.float32)
    blank = {name: np.full_like(getattr(entry, name), np.nan) for name in rne_postconstraint.BINDING.writes}
    sensors = entry.sensordata.copy()
    sensors[:, 1:7] = np.nan if previous is None else previous.readings[:, 1:7]
    data = entry.replace(**blank, sensordata=sensors)
    report = dict(frame=frame, nenv=nenv, batch_valid=[min(128, nenv - start) for start in range(0, nenv, 128)])
    resident = _chip(model, data, POST, report)
    assert _chip(model, resident, FRAME, report) is resident
    actual = _testing.resident_view(model, resident).read(*FIELDS)
    numpy_ref = launcher.run_segment(model, data, POST, device='reference')
    numpy_ref = launcher.run_segment(model, numpy_ref, FRAME, device='reference')
    errors = {}
    for name, want in reference.items():
        got = actual[name]
        result = score(name, got, want)
        assert result.ok and result.n == want.size, result.line()
        segment = FRAME if name == 'sensordata' else POST
        _testing.assert_kernel_fields(segment, '*', {name: got}, {name: getattr(numpy_ref, name)})
        errors[name] = float(abs(got - want).max())
    readings = actual['sensordata']
    for label, slots in [('force', FORCE), ('torque', TORQUE)]:
        want = reference['sensordata'][:, slots]
        result = score('sensordata', readings[:, slots], want)
        assert result.ok and result.n == 3 * nenv, result.line()
        errors[label] = float(abs(readings[:, slots] - want).max())
    np.testing.assert_array_equal(readings[:, [0, 7, 8, 9]], sensors[:, [0, 7, 8, 9]])
    axes = data.site_xmat.reshape(nenv, 3, 3)
    world = readings[:, 1:7].reshape(nenv, 2, 3) @ axes.swapaxes(1, 2)
    np.testing.assert_array_equal(world[:, 0], -data.xfrc_applied[:, 2, :3])
    np.testing.assert_array_equal(world[:, 1], moments)
    np.testing.assert_array_equal(actual['cfrc_int'][:, 1], -actual['cfrc_ext'][:, 2])
    report.update(max_abs=errors, lane0_pair=readings[0, 1:7].tolist())
    return Frame(world, readings, reference['sensordata'], data, actual['cfrc_int'])


@pytest.fixture(scope='module')
def sequence(force_torque_pair_setup):
    frames = {}
    previous = None
    for frame in ('unloaded', 'base', 'shifted', 'couple'):
        previous = _force_torque_pair_run(force_torque_pair_setup, frame, 129, previous)
        frames[frame] = previous
    return frames


@pytest.mark.parametrize('nenv', [1, 7])
def test_small_batch(force_torque_pair_setup, sequence, nenv):
    np.testing.assert_array_equal(_force_torque_pair_run(force_torque_pair_setup, 'couple', nenv).readings,
                                  sequence['couple'].readings[:nenv])


def test_load_onset(sequence):
    np.testing.assert_array_equal(sequence['unloaded'].world, 0)
    assert np.all(np.any(sequence['base'].world != 0, axis=2))


@pytest.mark.parametrize('before,after', [('base', 'shifted'), ('shifted', 'couple')])
def test_same_frame_delta(sequence, before, after):
    previous, current = sequence[before].world, sequence[after].world
    np.testing.assert_array_equal(current[:, 0], previous[:, 0])
    delta = current[:, 1] - previous[:, 1]
    expected = np.cross(SHIFT, current[:, 0]) if after == 'shifted' else np.broadcast_to(-COUPLE, delta.shape)
    assert np.all(np.any(expected != 0, axis=1))
    np.testing.assert_array_equal(delta, expected)


@pytest.mark.parametrize('fault', ['old_force', 'old_torque', 'omit_shift', 'overwrite_force', 'overwrite_guard'])
def test_reject_fault_force_torque_pair(force_torque_pair_setup, sequence, fault):
    from tests.support import kernel_contract_checks as _testing
    _, model, score = force_torque_pair_setup
    frame = 'base' if fault == 'old_force' else 'couple'
    current = sequence[frame]
    readings, data = current.readings, current.entry
    bad = readings.copy()
    report = dict(fault=fault, frame=frame, batch_valid=[128, 1])
    if fault == 'old_force':
        bad[:, FORCE] = sequence['unloaded'].readings[:, FORCE]
    elif fault in ('old_torque', 'omit_shift'):
        internal = current.internal.copy()
        if fault == 'old_torque':
            internal[:, 1, :3] = sequence['shifted'].internal[:, 1, :3]
            entry = data.replace(cfrc_int=internal)
        else:
            entry = data.replace(cfrc_int=internal, site_xpos=data.subtree_com[:, 1:2].copy())
        resident = _chip(model, entry, FRAME, report)
        bad = _testing.resident_view(model, resident).read('sensordata')['sensordata']
        np.testing.assert_array_equal(bad[:, FORCE], readings[:, FORCE])
        if fault == 'old_torque':
            np.testing.assert_array_equal(bad[:, TORQUE], sequence['shifted'].readings[:, TORQUE])
    elif fault == 'overwrite_force':
        bad[:, FORCE] = readings[:, TORQUE]
    else:
        bad[:, 7:] = readings[:, TORQUE]
    assert np.isfinite(bad).all()
    result = score('sensordata', bad, current.reference)
    assert not result.ok and result.err > result.tol, result.line()
    report.update(scaled_error=float(result.err), tolerance=float(result.tol))


ACC_SENSOR_HANDOFF_PHASES = ('supported', 'torque', 'spin', 'reload')


def _acc_sensor_handoff_check(stage, name, actual, reference):
    floor, limit = TOLS.for_model('*').lookup(stage, name, 'float32' if stage == 'forward' else 'chip')
    result = kernel_compare.metrics.check_array(name, actual, reference, floor, limit, np.float32)
    assert result.ok and result.n, f'{stage}.{name}: {result.line()}'
    return float(result.err / limit)


def _acc_sensor_handoff_launch(model, state, segment, report, launches):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    assert launcher.run_segment(model, state, segment, device='trn') is state
    record = launcher.last_run()
    assert record['executed'] == 'chip' and record['uploads'] == record['bytes_in'] == 0
    events = record['launches']
    kernel = (rne_postconstraint if segment == POST else sensor_acc_frame).build(model, G=1)
    assert [event['nenv'] for event in events] == [min(128, state.nenv - row) for row in range(0, state.nenv, 128)]
    for event, allocation in zip(events, _device.last_allocations(), strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == allocation['kernel'] == segment
        assert event['nenv'] == allocation['nenv'] and event['seconds'] > 0
        assert kernel.sbuf_allocated == allocation['sbuf_allocated']
        build = dict(inputs=dict(zip(kernel.input_names, kernel.shapes, strict=True)),
                     instructions=event['instructions'], sbuf_peak=event['sbuf_peak'],
                     sbuf_estimate=kernel.sbuf_estimate, sbuf_allocated=allocation['sbuf_allocated'])
        assert 0 < build['sbuf_allocated'] <= 212984 and 0 < build['sbuf_peak'] <= 212984
        assert sum(build['instructions'].values()) > 0
        assert report['builds'].setdefault(segment, build) == build
        launches.append([segment, event['nenv'], event['seconds']])


def _chain(model, state, report, launches):
    from neuron_sim.runtime import device as _device
    _acc_sensor_handoff_launch(model, state, POST, report, launches)
    produced = tuple(state.tensors['cacc'])
    consumed = []
    bind = _device._input

    def trace(data, name, index, transfers=None):
        tensor = bind(data, name, index, transfers)
        if name == 'cacc':
            assert data is state and tensor is produced[index]
            consumed.append(index)
        return tensor

    with patch.object(_device, '_input', trace):
        _acc_sensor_handoff_launch(model, state, FRAME, report, launches)
    assert consumed == list(range(len(produced)))
    assert all(left is right for left, right in zip(produced, state.tensors['cacc'], strict=True))


def _initial(mjm, index):
    data = mj.MjData(mjm)
    mj.mju_axisAngle2Quat(data.qpos[3:], np.array([1., -2., 2.]) / 3, .4 + index / 256)
    return data


def _load(mjm, rows, phase):
    for index, data in enumerate(rows):
        data.xfrc_applied.fill(0)
        scale = 1 + index / 256
        if phase in ('supported', 'torque'):
            data.xfrc_applied[:, :3] = -mjm.body_mass[:, None] * mjm.opt.gravity
        if phase == 'torque':
            data.xfrc_applied[1, 3:] = np.array([6., -9., 12.]) * scale
        if phase == 'reload':
            data.xfrc_applied[2] = np.array([-5., 8., 3., -4., 7., -9.]) * scale


def _solve(mjm, rows, model):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    POST_FIELDS = rne_postconstraint.BINDING.writes
    for data in rows:
        mj.mj_fwdPosition(mjm, data)
        mj.mj_sensorPos(mjm, data)
        mj.mj_fwdVelocity(mjm, data)
        mj.mj_fwdActuation(mjm, data)
        mj.mj_fwdAcceleration(mjm, data)
        mj.mj_fwdConstraint(mjm, data)
        assert not data.flg_rnepost and not data.warning.number.any()
    entry = loader.put_data(mjm, rows, model, np.float32)
    for name in POST_FIELDS:
        getattr(entry, name).fill(np.nan)
    entry.sensordata[:, 1:] = np.nan
    return entry


@pytest.fixture(scope='module')
def scene():
    mjm = _model()
    mjm.opt.timestep = .05
    model = loader.put_model(mjm).cast(np.float32)
    report = dict(target='trn2', dtype='float32', G=1, model='_model', timestep=mjm.opt.timestep,
                  reference=f'MuJoCo {mj.__version__} mj_step', replay='chip vs same-input float32 reference',
                  trajectory='forward.sensordata float32', launch_columns=['segment', 'nenv', 'execute_seconds'],
                  builds={}, frames=[], faults=[])
    yield mjm, model, report
    if path := os.getenv('ACC_SENSOR_HANDOFF_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(scene, request):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    POST_FIELDS = rne_postconstraint.BINDING.writes
    mjm, model, report = scene
    count = request.param
    rows = [_initial(mjm, index) for index in range(count)]
    independent = [_initial(mjm, index) for index in range(count)]
    frames = {}
    state = None
    inputs = set(rne_postconstraint.BINDING.reads + sensor_acc_frame.BINDING.reads).difference(POST_FIELDS)
    for phase in ACC_SENSOR_HANDOFF_PHASES:
        _load(mjm, rows, phase)
        entry = _solve(mjm, rows, model)
        if state is None:
            state = _device.upload(model, entry)
        else:
            recorder = Recorder()
            for name in sorted(inputs):
                _device.write(state, name, range(count), getattr(entry, name), recorder)
        before = entry.replace(**{name: _device.read_field(state, name) for name in inputs})
        launches = []
        _chain(model, state, report, launches)
        post = {name: _device.read_field(state, name) for name in POST_FIELDS}
        leaf = before.replace(**post)
        observed = _device.read_field(state, 'sensordata')
        np.testing.assert_array_equal(observed[:, 0], before.sensordata[:, 0])
        _load(mjm, independent, phase)
        for source, reference in zip(rows, independent, strict=True):
            mj.mj_Euler(mjm, source)
            mj.mj_step(mjm, reference)
            assert not reference.warning.number.any() and reference.flg_rnepost
        expected = np.stack([data.sensordata for data in independent])
        replay = launcher.run_segment(model, before, POST, device='reference')
        ratios = {name: _acc_sensor_handoff_check(POST, name, value, getattr(replay, name))
                  for name, value in post.items()}
        sensor = launcher.run_segment(model, leaf, FRAME, device='reference')
        ratios['sensordata'] = _acc_sensor_handoff_check(FRAME, 'sensordata', observed, sensor.sensordata)
        ratio = _acc_sensor_handoff_check('forward', 'sensordata', observed, expected)
        report['frames'].append(dict(nenv=count, phase=phase, launches=launches, replay_ratios=ratios,
                                     forward_ratio=ratio, max_abs_C=float(np.max(abs(observed - expected)))))
        frames[phase] = SimpleNamespace(before=before, leaf=leaf, observed=observed, expected=expected)
    return frames


def _slot(mjm, values, sensor):
    start = mjm.sensor(sensor).adr[0]
    return values[:, start:start + 3]


@pytest.mark.parametrize('phase', ACC_SENSOR_HANDOFF_PHASES)
def test_inertial_observation(scene, trajectory, phase):
    mjm, _, _ = scene
    frame = trajectory[phase]
    center = _slot(mjm, frame.observed, 'world_center')
    world = _slot(mjm, frame.observed, 'world_plus')
    local = _slot(mjm, frame.observed, 'local_plus')
    axes = frame.leaf.site_xmat[:, mjm.site('plus').id].reshape(-1, 3, 3)
    _acc_sensor_handoff_check(FRAME, 'sensordata', local, np.einsum('eji,ej->ei', axes, world))
    if phase == 'supported':
        np.testing.assert_array_equal(frame.before.qvel, 0)
        _acc_sensor_handoff_check('forward', 'sensordata', world, np.broadcast_to(-mjm.opt.gravity, world.shape))
    else:
        assert np.all(np.linalg.norm(world - center, axis=1) > 0)
        assert np.all(np.linalg.norm(world - local, axis=1) > 0)
    if phase in ('spin', 'reload'):
        assert np.all(np.linalg.norm(frame.before.qvel[:, 3:], axis=1) > 0)
        prior = trajectory[ACC_SENSOR_HANDOFF_PHASES[ACC_SENSOR_HANDOFF_PHASES.index(phase) - 1]].before
        assert np.all(np.any(frame.before.site_xmat != prior.site_xmat, axis=(1, 2, 3)))
        assert np.all(np.any(frame.before.xfrc_applied != prior.xfrc_applied, axis=(1, 2)))


@pytest.mark.parametrize('fault', ['stale_cacc', 'origin', 'world_axes'])
def test_reject_wrong_input(scene, trajectory, fault):
    from neuron_sim.runtime import device as _device
    mjm, model, report = scene
    frame = trajectory['reload']
    entry = frame.leaf
    site = mjm.site('plus').id
    if fault == 'stale_cacc':
        entry = entry.replace(cacc=trajectory['spin'].leaf.cacc)
    elif fault == 'origin':
        positions = entry.site_xpos.copy()
        positions[:, site] = entry.xpos[:, mjm.body('base').id]
        entry = entry.replace(site_xpos=positions)
    else:
        axes = entry.site_xmat.copy()
        axes[:, site] = np.eye(3)
        entry = entry.replace(site_xmat=axes)
    state = _device.upload(model, entry)
    launches = []
    _acc_sensor_handoff_launch(model, state, FRAME, report, launches)
    actual = _device.read_field(state, 'sensordata')
    assert np.isfinite(actual).all()
    wrong = _slot(mjm, actual, 'local_plus')
    expected = _slot(mjm, frame.expected, 'local_plus')
    replay = launcher.run_segment(model, frame.leaf, FRAME, device='reference')
    with pytest.raises(AssertionError, match=r'sensor_acc_frame\.sensordata'):
        _acc_sensor_handoff_check(FRAME, 'sensordata', wrong, _slot(mjm, replay.sensordata, 'local_plus'))
    with pytest.raises(AssertionError, match=r'forward\.sensordata'):
        _acc_sensor_handoff_check('forward', 'sensordata', wrong, expected)
    report['faults'].append(dict(fault=fault, nenv=entry.nenv, launches=launches,
                                 max_abs_C=float(np.max(abs(wrong - expected)))))
