"""Measure the actual trn2 builds and launches used by the activation replay.

Two consecutive observations of an eccentric site on Trainium.

Isolate transport velocity with matched pairs of eccentric site observations.

Isolate a site-only armature from a neighbouring sphere path.

Resident dual-reference pose observations on Trainium.

Paired early/late forces with resident activation commits.

Co-located accelerometers and gyros in distinct mounting frames on Trainium.

Observe both orders of a moving site pair in one Trainium state.

Cross-check resident site observations against independent MuJoCo trajectories.

Common translation of two spinning free bodies, from qpos/qvel on Trainium.

Exercise both fresh Trainium levels and grade the resident, source-labelled contacts.

Four active equality families through public resident steps.
"""

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from tests.support import extension_case_runner as gate
from tests.support import fixtures as testing
from tests.support.cases import equality_sequence as sequence
from tests.support.cases import nonconvex_capability as groove
from tests.support.chip_probe import resources
from tests.support.chip_probe import SIZES, Probe
from tests.support.segment_chip_measure import kernel_compare
from tests.actuation.core import test_filterexact_static_coefficient as regression
from tests.chip.rigid.test_tendon_armature_bias_chain import _chip, _ratio, _reject
from tests.solver.postconstraint.test_rne_site_acceleration_observation import TOLS, runner
from tests.runtime.test_launcher_behaviour import metrics, mjref, segments
from tests.chip.contact.test_convex import repeat
from tests.chip.contact.test_broadphase import segment_resources
from tests.contact.hfield import test_narrowphase_hfield_capsule as capsule
from tests.contact.hfield import test_narrowphase_hfield_convex as convex
from tests.contact.hfield.test_narrowphase_hfield_sphere import SEGMENT as SPHERE

pytestmark = pytest.mark.chip

compiler_threads = regression.compiler_threads


@pytest.mark.parametrize('case', regression.CASES, ids=str)
def test_chip(case, compiler_threads):
    from neuron_sim.runtime import conv as _conv, device as _device

    builds, launches = [], []
    compile_neff = _device._compile_neff

    def measure(kernel, folder):
        start = perf_counter()
        result = compile_neff(kernel, folder)
        elapsed = perf_counter() - start
        stats = resources(Path(folder))
        assert stats['neff_bytes'] > 0 and 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        builds.append(dict(segment=kernel.segment, seconds=elapsed, sbuf_allocated=kernel.sbuf_allocated,
                           sbuf_peak=kernel.sbuf_peak, **stats))
        return result

    def execute(module, model, data):
        segment = module.BINDING.segment
        state = launcher.run_segment(model, data, segment, device='trn')
        record = launcher.last_run()
        assert record['execution'] == 'chip'
        events = record['launches']
        assert sum(event['nenv'] for event in events) == data.nenv
        for event in events:
            assert event['executed'] == 'chip' and event['kernel'] == segment and event['seconds'] > 0
            launches.append(event['seconds'])
        return data.replace(**{name: _device.read_field(state, name) for name in module.BINDING.writes})

    with patch.object(_device, '_compile_neff', measure):
        regression.check_case(case, execute)
    assert {build['segment'] for build in builds} == {'general_drive_step', 'integrate_euler'}


POS, VEL = 'sensor_pos_frame', 'sensor_vel_frame'
MOVING_SENSOR_FRAME_KINDS = ('framepos', 'framequat', 'framexaxis', 'frameyaxis', 'framezaxis', 'framelinvel',
                             'frameangvel')
FIELDS = ('site_xpos', 'site_xmat', 'xquat', 'cvel', 'subtree_com')


@pytest.fixture(scope='module')
def scene():
    sensors = ['<clock name="before"/>']
    for prefix, ref in [('world', ''), ('moving', 'reftype="site" refname="base"')]:
        for kind in MOVING_SENSOR_FRAME_KINDS:
            sensors.append(f'<{kind} name="{prefix}_{kind}" objtype="site" objname="tip" {ref}/>')
        sensors.append(f'<clock name="after_{prefix}"/>')
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body><freejoint/><geom type="sphere" size=".1"/>
        <site name="base" pos=".24 -.13 .08" quat="1 .1 -.2 .15"/></body>
      <body><freejoint/><geom type="sphere" size=".1"/>
        <site name="tip" pos="-.17 .21 .14" quat="1 -.2 .13 .07"/></body>
    </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>''')
    channels = {}
    for index in range(model.nsensor):
        start = int(model.sensor_adr[index])
        channels[model.sensor(index).name] = slice(start, start + int(model.sensor_dim[index]))
    report = dict(target='trn2', core=0, timing='blocking session.execute seconds',
                  channels_half_open={key: [part.start, part.stop] for key, part in channels.items()}, runs=[])
    yield model, loader.put_model(model), channels, report['runs']
    if path := os.getenv('MOVING_SENSOR_FRAME_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _quat(axis, angle):
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.asarray(axis) / np.linalg.norm(axis)]


def _product(left, right):
    return np.r_[left[0] * right[0] - left[1:] @ right[1:],
                 left[0] * right[1:] + right[0] * left[1:] + np.cross(left[1:], right[1:])]


def _rotate(quat, vector):
    return vector + 2 * np.cross(quat[1:], quat[0] * vector + np.cross(quat[1:], vector))


def _state(model, case, frame, row):
    data = mj.MjData(model)
    phase = row / 180
    shift = np.array([.4, -.3, .2]) * (1 + phase + frame)
    spin = np.array([.3, -.6, .8]) * (.7 + phase + frame)
    for index in range(2):
        origin = np.array([phase, -.2, .3]) if not index else np.array([1.2, .5 + phase, -.4])
        quat = _quat([1, 2, -1], phase + .35 * index)
        linear = angular = np.zeros(3)
        if case == 'translation':
            origin += frame * shift
            linear = shift
        elif case == 'rotation':
            turn = _quat(spin, .27 + frame * .62)
            origin = _rotate(turn, origin)
            quat = _product(turn, quat)
            linear, angular = np.cross(spin, origin), spin
        elif not index:
            origin += frame * shift
            quat = _quat([2, -1, 3], .3 + phase + frame * .8)
            linear, angular = shift, spin
        elif case == 'relative':
            origin -= frame * shift / 2
            quat = _quat([-1, 3, 2], .5 - phase - frame * .9)
            linear, angular = -shift / 2, np.roll(spin, 1)
        data.qpos.reshape(2, 7)[index] = np.r_[origin, quat]
        data.qvel.reshape(2, 6)[index] = np.r_[linear, _rotate(quat * [1, -1, -1, -1], angular)]
    mj.mj_forward(model, data)
    return data


def _independent(model, data):
    sites = []
    for index, (pose, speed) in enumerate(zip(data.qpos.reshape(2, 7), data.qvel.reshape(2, 6), strict=True)):
        offset = _rotate(pose[3:], model.site_pos[index])
        angular = _rotate(pose[3:], speed[3:])
        sites.append((pose[:3] + offset, _product(pose[3:], model.site_quat[index]),
                      speed[:3] + np.cross(angular, offset), angular))
    base, basis, drift, spin = sites[0]
    point, quat, linear, angular = sites[1]
    inverse = basis * [1, -1, -1, -1]
    delta = point - base
    moving = (_rotate(inverse, delta), _product(inverse, quat),
              _rotate(inverse, linear - drift - np.cross(spin, delta)), _rotate(inverse, angular - spin))
    values = {}
    for prefix, (position, rotation, velocity, omega) in [('world', sites[1]), ('moving', moving)]:
        axes = [_rotate(rotation, axis) for axis in np.eye(3)]
        for kind, value in zip(MOVING_SENSOR_FRAME_KINDS, (position, rotation, *axes, velocity, omega), strict=True):
            values[f'{prefix}_{kind}'] = value
    return values


def _execute(model, state, segment, run):
    from neuron_sim.runtime import device as _device

    state = launcher.run_segment(model, state, segment, device='trn')
    record = launcher.last_run()
    assert record['execution'] == 'chip' and record['device'] == 'trn'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, state.nenv - row) for row in range(0, state.nenv, 128)]
    for item in launches:
        assert item['executed'] == 'chip' and item['kernel'] == segment and item['seconds'] > 0
    run[segment] = [{key: item[key] for key in ('executed', 'nenv', 'seconds')} for item in launches]
    return state, _device.read_field(state, 'sensordata')


def _check(actual, reference, rule, label):
    assert actual.dtype == np.float32 and actual.shape == reference.shape
    maximum = float(np.max(np.abs(actual - reference) / (np.abs(reference) + rule['floor'])))
    assert maximum <= rule['kernel'], f'{label}: {maximum} > {rule["kernel"]}'
    return maximum


@pytest.mark.parametrize('nenv', [128, 129])
@pytest.mark.parametrize('case', ['translation', 'rotation', 'reference_only', 'relative'])
def test_two_frames(scene, case, nenv):
    from neuron_sim.runtime import device as _device

    model, converted, channels, runs = scene
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    recorder = Recorder()
    previous = None
    for frame in range(2):
        rows = [_state(model, case, frame, row) for row in range(nenv)]
        expected = np.stack([data.sensordata for data in rows])
        analytic = [_independent(model, data) for data in rows]
        for row, data in enumerate(rows):
            data.sensordata[:] = -1000 - row * model.nsensordata - np.arange(model.nsensordata)
        inputs = loader.put_data(model, rows, converted, dtype=np.float32)
        if not frame:
            state, before = inputs, inputs.sensordata.copy()
        else:
            for name in FIELDS:
                _device.write(state, name, np.arange(nenv), getattr(inputs, name), recorder)
        run = dict(case=case, frame=frame, nenv=nenv, max_scaled={})
        runs.append(run)
        for segment in (POS, VEL):
            state, actual = _execute(converted, state, segment, run)
            rule = testing._comparison_entry(table, segment, 'moving_sensor_frame', 'sensordata', expected)
            untouched = np.ones(model.nsensordata, bool)
            errors = {'C': [], 'analytic': []}
            for name, part in channels.items():
                if name not in analytic[0] or name.endswith('vel') != (segment == VEL):
                    continue
                untouched[part] = False
                errors['C'].append(_check(actual[:, part], expected[:, part], rule, name))
                independent = np.stack([values[name] for values in analytic])
                errors['analytic'].append(_check(actual[:, part], independent, rule, name))
            run['max_scaled'][segment] = {key: max(values) for key, values in errors.items()}
            assert actual[:, untouched].tobytes() == before[:, untouched].tobytes()
            before = actual
        if frame and case == 'relative':
            _reject_faults(converted, inputs, previous, expected, channels, table, runs)
        previous = inputs


def _reject_faults(model, inputs, previous, expected, channels, table, runs):
    for fault in ('ignore_spin', 'stale_reference'):
        fields = {name: getattr(inputs, name).copy() for name in FIELDS}
        if fault == 'ignore_spin':
            offset = inputs.site_xpos[:, 0] - inputs.subtree_com[:, 1]
            fields['cvel'][:, 1, 3:] += np.cross(inputs.cvel[:, 1, :3], offset)
            fields['cvel'][:, 1, :3] = 0
        else:
            for name, array in fields.items():
                index = 0 if name.startswith('site_') else 1
                array[:, index] = getattr(previous, name)[:, index]
        state = inputs.replace(**fields)
        run = dict(fault=fault, frame=1, nenv=inputs.nenv, rejected=[])
        runs.append(run)
        for segment in (POS, VEL):
            state, actual = _execute(model, state, segment, run)
            rule = testing._comparison_entry(table, segment, 'moving_sensor_frame', 'sensordata', expected)
            for name, part in channels.items():
                if not name.startswith(('world_', 'moving_')) or name.endswith('vel') != (segment == VEL):
                    continue
                if name.startswith('world_') or (fault == 'ignore_spin' and segment == POS):
                    _check(actual[:, part], expected[:, part], rule, name)
                else:
                    with pytest.raises(AssertionError, match=name):
                        _check(actual[:, part], expected[:, part], rule, name)
                    run['rejected'].append(name)


TOLERANCES = metrics.Tolerances.load()
ACTUATOR_GROUP_FIELDS = ('actuator_force', 'act_dot', 'qfrc_actuator')
ACTUATOR_GROUP_SIZES = (1, 7, 129)
ACTUATOR_GROUP_XML = """
<mujoco>
  <option gravity="0 0 0" timestep="0.015625"/>
  <worldbody><body>
    <joint name="shared" type="slide" axis="1 0 0"/>
    <geom type="sphere" size=".1" mass="2"/>
  </body></worldbody>
  <actuator>
    <general joint="shared" group="{left}" gear="2" dyntype="filter" dynprm=".125" gainprm="3"/>
    <motor joint="shared" group="{right}" gear=".5" ctrlrange="-1 1"/>
    <general joint="shared" group="{right}" gear="-3" dyntype="filter" dynprm=".25" gainprm="2"/>
  </actuator>
</mujoco>
"""


def _inputs(source, model, nenv):
    rows = []
    for index in range(nenv):
        offset = index / 1024
        row = mujoco.MjData(source)
        row.qpos[0], row.qvel[0] = .25 + offset, -.5 + offset
        row.act[:] = (.375 + offset, -.25 - offset)
        row.ctrl[:] = (-.75 + offset, 1 + offset, .625 + offset)
        mujoco.mj_fwdPosition(source, row)
        mujoco.mj_fwdVelocity(source, row)
        row.act_dot[:] = (31, -32)
        row.actuator_force[:] = (41, 42, 43)
        row.qfrc_actuator[:] = -51
        rows.append(row)
    return rows, loader.put_data(source, rows, model, np.float32)


def _compare(actual, expected):
    errors = {}
    for name in ACTUATOR_GROUP_FIELDS:
        floor, tol = TOLERANCES.lookup('actuation', name, 'chip')
        check = metrics.check_array(name, actual[name], expected[name], floor, tol, 'float32')
        assert check.ok, check.line()
        errors[name] = float(check.err)
    return errors


def _sequence(nenv, groups, disable_index):
    from neuron_sim.runtime import device as _device

    source = mujoco.MjModel.from_xml_string(ACTUATOR_GROUP_XML.format(left=groups[0], right=groups[1]))
    mask = 1 << groups[disable_index]
    models = {}
    for option in (mask, 0):
        source.opt.disableactuator = option
        models[option] = loader.put_model(source).cast(np.float32)
    rows, data = _inputs(source, models[0], nenv)
    state = _device.upload(models[0], data)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    calls, outputs, kernels = [], [], {}
    acts = {'A': data.act, 'B': -.5 * data.act}
    previous = 'A'
    for option, label in ((0, 'A'), (mask, 'A'), (0, 'A'), (mask, 'A'), (mask, 'B'), (0, 'B')):
        model = models[option]
        assert model.opt.disableactuator == option
        source.opt.disableactuator = option
        if previous != label:
            _device.write(state, 'act', np.arange(nenv), acts[label], Recorder())
        previous = label
        for row, act in zip(rows, acts[label], strict=True):
            row.act[:] = act
            mujoco.mj_fwdActuation(source, row)
        expected = {name: np.stack([getattr(row, name) for row in rows]) for name in ACTUATOR_GROUP_FIELDS}

        result = launcher.run_segment(model, state, 'actuation', device='trn')
        assert result is state
        record = launcher.last_run()
        assert record['device'] == 'trn' and record['execution'] == 'chip'
        launches = record['launches']
        assert [item['nenv'] for item in launches] == batches
        for item in launches:
            assert item['kernel'] == 'actuation' and item['executed'] == 'chip' and item['seconds'] > 0
            info = {key: item[key] for key in ('kernel', 'executed', 'instructions', 'sbuf_peak')}
            assert kernels.setdefault(str(option), info) == info
        for name in ('act', 'ctrl', 'actuator_moment', 'qpos', 'qvel'):
            want = acts[label] if name == 'act' else getattr(data, name)
            np.testing.assert_array_equal(_device.read_field(state, name), want, err_msg=name)
        actual = {name: _device.read_field(state, name) for name in ACTUATOR_GROUP_FIELDS}
        errors = _compare(actual, expected)
        disabled = (option & (1 << source.actuator_group)) != 0
        np.testing.assert_array_equal(actual['actuator_force'][:, disabled], 0)
        assert np.all(actual['actuator_force'][:, ~disabled] != 0)
        assert np.all(actual['act_dot'] != 0) and np.all(actual['qfrc_actuator'] != 0)
        outputs.append(actual)
        calls.append(dict(disableactuator=option, state=label, chip_s=[item['seconds'] for item in launches],
                          max_error=errors, chip={name: actual[name][-1].tolist() for name in ACTUATOR_GROUP_FIELDS},
                          mujoco={name: expected[name][-1].tolist() for name in ACTUATOR_GROUP_FIELDS}))
    for name in ACTUATOR_GROUP_FIELDS:
        np.testing.assert_array_equal(outputs[0][name], outputs[2][name])
        np.testing.assert_array_equal(outputs[1][name], outputs[3][name])
    assert np.all(outputs[4]['act_dot'] != outputs[3]['act_dot'])
    report = dict(nenv=nenv, actuator_group=source.actuator_group.tolist(), batches=batches,
                  sample_env=nenv - 1, ctrl=data.ctrl[-1].tolist(), gear=source.actuator_gear[:, 0].tolist(),
                  act={key: val[-1].tolist() for key, val in acts.items()}, kernels=kernels, calls=calls)
    return report, outputs


def _case(nenv, disable_index):
    original, first = _sequence(nenv, (0, 30), disable_index)
    swapped, second = _sequence(nenv, (30, 0), disable_index)
    for before, after in zip(first, second, strict=True):
        for name in ACTUATOR_GROUP_FIELDS:
            np.testing.assert_array_equal(before[name], after[name], err_msg=name)
    return [original, swapped]


@pytest.mark.parametrize('nenv', ACTUATOR_GROUP_SIZES)
@pytest.mark.parametrize('disable_index', (0, 1))
def test_group_replay(nenv, disable_index):
    _case(nenv, disable_index)


ROTATING_REFERENCE_KINDS = ('framepos', 'framelinvel', 'frameangvel')


@pytest.fixture(scope='module')
def rotating_reference_scene():
    sensors = ['<clock/>']
    for name in ('base', 'tip', 'relative'):
        obj = 'base' if name == 'base' else 'tip'
        ref = 'reftype="site" refname="base"' if name == 'relative' else ''
        for kind in ROTATING_REFERENCE_KINDS:
            sensors.append(f'<{kind} name="{name}_{kind}" objtype="site" objname="{obj}" {ref}/>')
        sensors.append('<clock/>')
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body><freejoint/><geom size=".08"/>
        <site name="base" pos=".23 -.18 .12" quat=".8 .2 -.4 .3"/></body>
      <body><freejoint/><geom size=".09"/>
        <site name="tip" pos="-.31 .16 .19" quat=".7 -.3 .2 .4"/></body>
    </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>''')
    slots = {model.sensor(index).name: int(start) for index, start in enumerate(model.sensor_adr)
             if model.sensor(index).name}
    report = dict(target='trn2', logical_core=0, timing='blocking session.execute seconds',
                  starts=slots, kernels={}, pairs=[])
    yield model, loader.put_model(model), slots, report
    if path := os.getenv('ROTATING_REFERENCE_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _matrix(quat):
    result = np.empty(9)
    mj.mju_quat2Mat(result, quat)
    return result.reshape(3, 3)


def _frame(model, case, row, frame):
    phase = row / 160
    data = mj.MjData(model)
    poses = data.qpos.reshape(2, 7)
    speeds = data.qvel.reshape(2, 6)
    poses[:, 3:] = [[1, .24 + phase, -.13, .35], [.92, -.28, .37, .12 - phase]]
    poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
    rotations = np.stack([_matrix(pose[3:]) for pose in poses])
    basis = rotations[0] @ _matrix(model.site_quat[0])
    local = np.array([1.1 + phase, -.63, .42 + phase / 2])
    arm = basis @ local
    slide = np.zeros(3) if case == 'corotate' else np.array([.37, -.28 - phase, .54])
    spin = np.array([.6, -.75, 1.1]) * (1 + phase / 2)
    relative_spin = -2 * spin if case == 'counter' else np.zeros(3)
    drift = np.array([-.41, .72 + phase, .33])
    delta = np.cross(spin, arm) + basis @ slide
    base_spin = (1 + .5 * frame) * spin
    origin = np.array([.22, -.34, phase])
    for index, rotation in enumerate(rotations):
        offset = rotation @ model.site_pos[index]
        omega = base_spin + index * relative_spin
        poses[index, :3] = origin + index * arm - offset
        speeds[index, :3] = drift + index * delta - np.cross(omega, offset)
        speeds[index, 3:] = rotation.T @ omega
    mj.mj_forward(model, data)
    transport = .5 * frame * np.cross(basis.T @ spin, local)
    return data, np.stack((local, slide - transport, basis.T @ relative_spin))


def _rotating_reference_check(actual, expected, rule, label):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    error = np.abs(actual - expected) / (np.abs(expected) + rule['floor'])
    maximum = float(error.max())
    assert maximum <= rule['kernel'], f'{label}: {maximum} > {rule["kernel"]}'
    return maximum


def _observe(scene, case, nenv, frame, rules, pair):
    from neuron_sim.runtime import device as _device

    model, converted, slots, report = scene
    rows, analytic = zip(*(_frame(model, case, row, frame) for row in range(nenv)), strict=True)
    reference = np.stack([data.sensordata for data in rows])
    analytic = np.stack(analytic)
    for row, data in enumerate(rows):
        data.sensordata[:] = -(1 + frame * nenv + row) * model.nsensordata - np.arange(model.nsensordata)
    state = loader.put_data(model, list(rows), converted, dtype=np.float32)
    before = state.sensordata.copy()
    run = dict(frame=frame, launches={}, max_scaled_C={}, max_scaled_local={})
    pair['frames'].append(run)
    for segment in (POS, VEL):
        state = launcher.run_segment(converted, state, segment, device='trn')
        record = launcher.last_run()
        assert record['execution'] == 'chip' and record['device'] == 'trn'
        launches = record['launches']
        assert [item['nenv'] for item in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]
        for item in launches:
            assert item['kernel'] == segment and item['executed'] == 'chip' and item['seconds'] > 0
        report['kernels'][segment] = {key: launches[0][key] for key in ('instructions', 'sbuf_peak')}
        run['launches'][segment] = [{key: item[key] for key in ('nenv', 'seconds', 'executed')} for item in launches]
        actual = _device.read_field(state, 'sensordata')
        untouched = np.ones(model.nsensordata, dtype=bool)
        for name, start in slots.items():
            prefix, kind = name.split('_')
            if (kind == 'framepos') != (segment == POS):
                continue
            part = slice(start, start + 3)
            untouched[part] = False
            measured = actual[:, part]
            run['max_scaled_C'][name] = _rotating_reference_check(measured, reference[:, part], rules[segment], name)
            if prefix == 'relative':
                target = analytic[:, ROTATING_REFERENCE_KINDS.index(kind)]
                run['max_scaled_local'][kind] = _rotating_reference_check(measured, target, rules[segment], name)
        assert actual[:, untouched].tobytes() == before[:, untouched].tobytes()
        before = actual.copy()
    values = {name: reference[:, start:start + 3] for name, start in slots.items()}
    chip = {name: actual[:, start:start + 3] for name, start in slots.items()}
    run['last_row_chip'] = {name: field[-1].tolist() for name, field in chip.items()}
    basis = np.stack([data.site_xmat[0].reshape(3, 3) for data in rows])
    _rotating_reference_reject(values, basis, rules, run, case)
    return values, chip


def _difference(values, kind):
    return values['tip_' + kind] - values['base_' + kind]


def _rotating_reference_reject(values, basis, rules, run, case):
    arm = _difference(values, 'framepos')
    delta = _difference(values, 'framelinvel')
    correction = np.cross(arm, values['base_frameangvel'])
    inverse = basis.transpose(0, 2, 1)
    faults = {
        'world_only': delta,
        'no_transport': np.matvec(inverse, delta),
        'no_base_translation': np.matvec(inverse, values['tip_framelinvel'] + correction),
        'reversed_cross': np.matvec(inverse, delta - correction),
    }
    if case != 'corotate' or run['frame']:
        faults['wrong_axes'] = np.matvec(basis, delta + correction)
    witnesses = [(name, wrong, 'framelinvel', VEL) for name, wrong in faults.items()]
    witnesses.append(('position_world_axes', arm, 'framepos', POS))
    if case == 'counter':
        witnesses.append(('angular_world_axes', _difference(values, 'frameangvel'), 'frameangvel', VEL))
    run['rejected'] = []
    for fault, wrong, kind, segment in witnesses:
        with pytest.raises(AssertionError, match=fault):
            _rotating_reference_check(wrong.astype(np.float32), values['relative_' + kind], rules[segment], fault)
        run['rejected'].append(fault)


@pytest.mark.parametrize('nenv', [1, 128, 129])
@pytest.mark.parametrize('case', ['corotate', 'slide', 'counter'])
def test_transport(rotating_reference_scene, case, nenv):
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    rules = {segment: testing._entry(table, segment, 'rotating_reference', 'sensordata') for segment in (POS, VEL)}
    pair = dict(case=case, nenv=nenv, frames=[])
    rotating_reference_scene[-1]['pairs'].append(pair)
    first, chip_first = _observe(rotating_reference_scene, case, nenv, 0, rules, pair)
    second, chip_second = _observe(rotating_reference_scene, case, nenv, 1, rules, pair)
    pair['max_world_difference_drift_C'] = {}
    for kind in ROTATING_REFERENCE_KINDS:
        drift = np.abs(_difference(first, kind) - _difference(second, kind)).max()
        assert drift < 1e-13
        pair['max_world_difference_drift_C'][kind] = float(drift)
    for name in ('base_frameangvel', 'relative_framelinvel'):
        changes = np.linalg.norm(chip_second[name] - chip_first[name], axis=1)
        assert changes.min() > .1
        pair['min_chip_change_' + name] = float(changes.min())


MIXED_TENDON_ARMATURE_XML = """<mujoco><option jacobian="sparse" gravity="-1 -2 -3"/>
  <worldbody>
    <geom name="guide" type="sphere" size=".5" contype="0" conaffinity="0"/>
    <site name="left" pos="-1 .125 0"/><site name="base" pos="-.75 -.25 -.5"/>
    <body>
      <joint name="shared" type="slide" axis="1 0 0"/><geom size=".05" mass="1"/>
      <body pos="1 .125 0">
        <joint name="path" type="slide" axis="0 1 0"/><geom size=".05" mass="1"/>
        <site name="right"/>
      </body>
      <body pos=".25 0 .25">
        <joint name="load" type="slide" axis="0 0 1"/><geom size=".05" mass="2"/>
        <site name="tip"/>
      </body>
    </body>
  </worldbody><tendon>
    <spatial name="route"><site site="left"/><geom geom="guide"/><site site="right"/></spatial>
    <spatial name="loaded" armature="{armature}"><site site="base"/><site site="tip"/></spatial>
  </tendon></mujoco>"""
MIXED_TENDON_ARMATURE_SIZES = (1, 8, 129)
FAULTS = ('wrong_tendon', 'stale_pose', 'missing_bias')


def _frames(source, size):
    states = []
    rigid = np.empty((size, source.nv), np.float32)
    for index in range(size):
        state = mujoco.MjData(source)
        state.qpos[:] = (.125 + (index // 16) / 128, 1.5 * (index % 2), (-.25, .5)[index // 2 % 2])
        state.qvel[:] = np.array([1., .5, -.75]) * (1, 0, -1, 2)[index // 4 % 4]
        mujoco.mj_forward(source, state)
        force = np.empty(source.nv)
        mujoco.mj_rne(source, state, 0, force)
        rigid[index] = force
        states.append(state)
    return states, rigid


def _mixed_tendon_armature_compare(source, states, actual, numpy_ref):
    from tests.chip.rigid.test_tendon_armature_bias_chain import STAGES

    rules = metrics.CaseTolerances(metrics.Tolerances.load(), {})
    ratios = {'float32_vs_C': {}, 'chip_vs_reference': {}}
    for stage in STAGES:
        name = stage.BINDING.segment
        segment = segments.get(name)
        expected = [runner.snapshot(segment, source, state, None) for state in states]
        case = runner.Case(segment, name, '*', '', None, len(states), 0, 0, 1, source, source, states, expected, {})
        for key, checks in (
            ('float32_vs_C', runner.compare(case, actual, rules, 'float32', np.float32)),
            ('chip_vs_reference', kernel_compare.kernel_vs_reference(case, actual, numpy_ref, rules, 'chip')),
        ):
            assert {check.field.split(':')[-1] for check in checks} == set(segment.writes)
            for check in checks:
                assert check.ok, check.line()
                ratios[key][check.field.split(':')[-1]] = float(check.err / check.tol) if check.tol else 0.
    return ratios


def _run(size, armature):
    from nki.compiler import driver
    from tests.chip.rigid.test_tendon_armature_bias_chain import STAGES
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(MIXED_TENDON_ARMATURE_XML.format(armature=armature))
    np.testing.assert_array_equal(source.tendon_armature, [0, armature])
    model = loader.put_model(source).cast(np.float32)
    states, rigid = _frames(source, size)
    entry = loader.put_data(source, states, model, np.float32)
    inputs = set().union(*(stage.BINDING.reads for stage in STAGES)) - {'ten_J', 'qfrc_bias'}
    initial = loader.make_data(model, size, np.float32).replace(
        qfrc_bias=rigid, **{name: getattr(entry, name) for name in inputs})
    builds, launches = [], {}
    compile_neff = driver._compile_bir_to_neff

    def measure(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        started = perf_counter()
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        elapsed = perf_counter() - started
        stats = _testing.instruction_report(STAGES[len(builds)].build(model))
        stats.update(bir_to_neff_seconds=elapsed, compiled=resources(Path(options.artifacts_dir)))
        assert stats['compiled']['neff_bytes'] > 0
        builds.append(stats)
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', measure):
        actual = _chip(model, initial, STAGES, launches)
    assert len(builds) == len(STAGES)
    reference = initial
    for stage in STAGES:
        reference = launcher.run_segment(model, reference, stage.BINDING.segment, device='reference')
    numpy_ref = loader.get_data(model, reference)
    ratios = _mixed_tendon_armature_compare(source, states, actual, numpy_ref)
    expected = {'M': np.stack([mjref.dense(source, state, 'M') for state in states]),
                'qfrc_bias': np.stack([state.qfrc_bias for state in states])}
    stats = dict(armature=source.tendon_armature.tolist(), builds=builds, launch_seconds=launches,
                 error_over_limit=ratios)
    return model, initial, actual, numpy_ref, expected, stats


@cache
def _pair(size):
    from tests.chip.rigid.test_tendon_armature_bias_chain import STAGES

    _, _, baseline, _, unarmed, off = _run(size, 0)
    model, initial, actual, numpy_ref, expected, on = _run(size, 1.5)
    for name in STAGES[0].BINDING.writes:
        np.testing.assert_array_equal(actual[name], baseline[name])
    np.testing.assert_array_equal(baseline['qfrc_bias'], initial.qfrc_bias)
    delta = {name: actual[name].astype(np.float64) - baseline[name] for name in expected}
    ratios = {name: _ratio(value, expected[name], unarmed[name]) for name, value in delta.items()}
    jac = actual['ten_J'].astype(np.float64)
    outer = 1.5 * jac[:, 1, :, None] * jac[:, 1, None, :]
    ratios['site_outer'] = _ratio(outer, expected['M'], unarmed['M'])
    assert max(ratios.values()) <= 1, ratios
    mass, bias = delta['M'], delta['qfrc_bias']
    np.testing.assert_array_equal(mass[:, 1, :], 0)
    np.testing.assert_array_equal(mass[:, :, 1], 0)
    np.testing.assert_array_equal(bias[:, 1], 0)
    assert np.all(mass[:, 0, 2] != 0) and np.all(bias[0, [0, 2]] != 0)
    if size > 1:
        np.testing.assert_array_equal(actual['ten_wrapnum'][:4], [[4, 2], [2, 2]] * 2)
        assert not np.array_equal(jac[0, 0], jac[1, 0])
        np.testing.assert_array_equal(jac[0, 1], jac[1, 1])
        np.testing.assert_array_equal(jac[0, 0], jac[2, 0])
        assert not np.array_equal(jac[0, 1], jac[2, 1])
        for value in delta.values():
            np.testing.assert_array_equal(value[:4:2], value[1:4:2])
            assert not np.array_equal(value[0], value[2])
        np.testing.assert_array_equal(mass[:4], mass[4:8])
        np.testing.assert_array_equal(bias[4:8], 0)
    if size > 128:
        np.testing.assert_array_equal(bias[:4], bias[8:12])
        np.testing.assert_array_equal(mass[:4], mass[12:16])
        assert not np.array_equal(jac[0, 1], jac[128, 1])
    stats = dict(nenv=size, off=off, on=on, delta_error_over_bound=ratios,
                 wrapnum=actual['ten_wrapnum'][:4].tolist(), jacobian=jac[:4].tolist(),
                 delta_M02=mass[:8, 0, 2].tolist(), delta_bias=bias[:8].tolist())
    return model, initial, actual, numpy_ref, expected, baseline, unarmed, stats


def _inject(size, fault):
    from tests.chip.rigid.test_tendon_armature_bias_chain import STAGES

    model, initial, actual, numpy_ref, expected, baseline, unarmed, _ = _pair(size)
    launches = {}
    if fault == 'missing_bias':
        wrong = {'qfrc_bias': initial.qfrc_bias}
    else:
        jac = actual['ten_J'].copy()
        if fault == 'wrong_tendon':
            jac[:, 1] = jac[:, 0]
        else:
            other = np.arange(size) ^ 2
            other[other >= size] = 2
            jac[:, 1] = actual['ten_J'][other, 1]
        assert np.all(np.any(jac[:, 1] != actual['ten_J'][:, 1], axis=1))
        replay = _chip(model, initial.replace(ten_J=jac), STAGES[1:], launches)
        wrong = {name: replay[name] for name in expected}
    rejected = {name: _reject(name, value, numpy_ref, baseline, expected, unarmed) for name, value in wrong.items()}
    return dict(launch_seconds=launches, rejected=rejected)


@pytest.mark.parametrize('size', MIXED_TENDON_ARMATURE_SIZES)
def test_mixed_tendon_armature(size):
    _pair(size)


@pytest.mark.parametrize('size', MIXED_TENDON_ARMATURE_SIZES[1:])
@pytest.mark.parametrize('fault', FAULTS)
def test_reject_misattribution(size, fault):
    _inject(size, fault)


SEGMENT = 'sensor_pos_frame'
KINDS = ('framepos', 'framequat', 'framexaxis', 'frameyaxis', 'framezaxis')
FRAMES = ('base', 'shift', 'turn', 'reset', 'combined', 'common')
FRAME_ORIGIN_FIELDS = ('site_xpos', 'site_xmat', 'xquat')


@pytest.fixture(scope='module')
def frame_origin_scene():
    from neuron_sim.runtime import device as _device

    sensors = ['<clock name="before"/>']
    for index, kind in enumerate(KINDS):
        for ref in ('left', 'right') if index % 2 == 0 else ('right', 'left'):
            sensors.append(f'<{kind} name="{ref}_{kind}" objtype="site" objname="tip" '
                           f'reftype="site" refname="{ref}"/>')
        sensors.append(f'<clock name="guard_{index}"/>')
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body><freejoint/><geom size=".08"/><site name="left" pos=".2 -.1 .13" quat="1 .2 .1 -.3"/></body>
      <body><freejoint/><geom size=".08"/><site name="tip" pos="-.14 .17 .25" quat="1 -.2 .3 .1"/></body>
      <body><freejoint/><geom size=".08"/><site name="right" pos=".1 .25 -.2" quat="1 .3 -.1 .2"/></body>
    </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>''')
    channels = {}
    layout = {}
    for index in range(model.nsensor):
        sensor = model.sensor(index)
        start = int(model.sensor_adr[index])
        stop = start + int(model.sensor_dim[index])
        layout[sensor.name] = dict(id=index, start=start, stop=stop)
        if model.sensor_type[index] == mj.mjtSensor.mjSENS_CLOCK:
            continue
        ref, kind = sensor.name.split('_')
        assert model.sensor_type[index] == getattr(mj.mjtSensor, f'mjSENS_{kind.upper()}')
        assert model.sensor_objtype[index] == model.sensor_reftype[index] == mj.mjtObj.mjOBJ_SITE
        assert model.sensor_objid[index] == model.site('tip').id
        assert model.sensor_refid[index] == model.site(ref).id
        layout[sensor.name].update(objid=model.site('tip').id, refid=model.site(ref).id)
        channels[sensor.name] = slice(start, stop)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    rule = testing._entry(table, SEGMENT, 'frame_origin', 'sensordata')
    report = dict(segment=SEGMENT, target='trn2', core=_device._CORE, sensors=layout,
                  samples='last logical row in sensor address order; SHA256 over all float32 rows', runs=[])
    yield model, loader.put_model(model), channels, rule, report['runs']
    if path := os.getenv('FRAME_ORIGIN_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _frame_origin_quat(axis, angle):
    result = np.empty(4)
    mj.mju_axisAngle2Quat(result, axis / np.linalg.norm(axis), angle)
    return result


def _mul(first, second):
    result = np.empty(4)
    mj.mju_mulQuat(result, first, second)
    return result


def _frame_origin_rotate(quat, vector):
    result = np.empty(3)
    mj.mju_rotVecQuat(result, vector, quat)
    return result


def _row(model, case, frame, row, fault=None):
    data = mj.MjData(model)
    phase = row / 170
    common = _frame_origin_quat([2, -3, 1], .85 + phase)
    poses = {}
    for name, origin, axis, angle, delta in (
        ('right', [-.5, .8, -.3], [1, -1, 2], -.7, [-.21, .5, .32]),
        ('tip', [1.3, .5, .7], [-2, 3, 1], .95, [0, 0, 0]),
        ('left', [.3, -.6, .1], [2, 1, -3], .47, [.4, -.23, .17]),
    ):
        position = np.array(origin) + phase * np.array(axis) / 3
        quat = _frame_origin_quat(axis, angle + phase)
        if name != 'tip' and case in (name, 'both', 'async'):
            mode = 'combined' if frame == 'common' else frame
            if case == 'async' and frame in ('turn', 'shift'):
                modes = ('base', 'shift', 'turn', 'combined')
                mode = modes[(row + FRAMES.index(frame) + (name == 'right')) % 4]
            if mode in ('turn', 'combined') and not (fault == 'stale_rotation' and name == 'left'):
                quat = _mul(_frame_origin_quat([1, 3, -2], angle - 1.2 - phase), quat)
            if mode in ('shift', 'combined'):
                shift = np.array(delta) * (1 + phase)
                position += _frame_origin_rotate(quat, shift) if fault == 'local_shift' and name == 'left' else shift
        if frame == 'common':
            position = _frame_origin_rotate(common, position) + [.7, -.6, .4]
            quat = _mul(common, quat)
        poses[name] = position, quat
    if fault == 'other_reference':
        poses['left'] = poses['right']
    for name, (position, quat) in poses.items():
        site = model.site(name).id
        body = model.site_bodyid[site]
        address = model.jnt_qposadr[model.body_jntadr[body]]
        body_quat = _mul(quat, model.site_quat[site] * [1, -1, -1, -1])
        data.qpos[address:address + 3] = position - _frame_origin_rotate(body_quat, model.site_pos[site])
        data.qpos[address + 3:address + 7] = body_quat
    mj.mj_forward(model, data)
    return data


def _frame_origin_inputs(model, converted, case, frame, nenv, fault=None):
    rows = [_row(model, case, frame, row, fault) for row in range(nenv)]
    expected = np.stack([data.sensordata for data in rows])
    for row, data in enumerate(rows):
        data.sensordata[:] = -100 - row * model.nsensordata - np.arange(model.nsensordata)
    return loader.put_data(model, rows, converted, dtype=np.float32), expected


def _frame_origin_execute(converted, state, run):
    from neuron_sim.runtime import device as _device

    result = launcher.run_segment(converted, state, SEGMENT, device='trn')
    if isinstance(state, _device.DeviceData):
        assert result is state
    record = launcher.last_run()
    assert record['device'] == 'trn' and record['execution'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, state.nenv - row) for row in range(0, state.nenv, 128)]
    for item in launches:
        assert item['executed'] == 'chip' and item['kernel'] == SEGMENT and item['seconds'] > 0
    actual = _device.read_field(result, 'sensordata')
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    run.update(launches=launches, sha256=hashlib.sha256(actual.tobytes()).hexdigest(), readback=actual[-1].tolist())
    return result, actual


def _frame_origin_check(actual, expected, rule, name):
    error = np.abs(actual - expected) / (np.abs(expected) + rule['floor'])
    maximum = float(error.max())
    assert maximum <= rule['kernel'], f'{name}: {maximum} at {np.unravel_index(error.argmax(), error.shape)}'
    return maximum


@pytest.mark.parametrize('nenv', [1, 128, 129])
@pytest.mark.parametrize('case', ['left', 'right', 'both', 'async'])
def test_origin_and_orientation(frame_origin_scene, case, nenv):
    from neuron_sim.runtime import device as _device

    model, converted, channels, rule, runs = frame_origin_scene
    recorder = Recorder()
    guards = model.sensor_adr[model.sensor_type == mj.mjtSensor.mjSENS_CLOCK]
    state = combined = previous = None
    for frame in FRAMES:
        inputs, expected = _frame_origin_inputs(model, converted, case, frame, nenv)
        run = dict(case=case, frame=frame, nenv=nenv, max_scaled={}, updated_rows={})
        if state is None:
            state = inputs
        else:
            for field in FRAME_ORIGIN_FIELDS:
                values = getattr(inputs, field)
                changed = np.flatnonzero((values != getattr(previous, field)).reshape(nenv, -1).any(axis=1))
                _device.write(state, field, changed, values[changed], recorder)
                run['updated_rows'][field] = len(changed)
        previous = inputs
        state, actual = _frame_origin_execute(converted, state, run)
        assert actual.shape == expected.shape
        assert actual[:, guards].tobytes() == inputs.sensordata[:, guards].tobytes()
        for name, part in channels.items():
            run['max_scaled'][name] = _frame_origin_check(actual[:, part], expected[:, part], rule, name)
        if frame == 'combined':
            assert all(count == nenv for count in run['updated_rows'].values())
            combined = expected
        if frame == 'common':
            for name, part in channels.items():
                _frame_origin_check(actual[:, part], combined[:, part], rule, name)
        runs.append(run)
    if case == 'both' and nenv == 129:
        for fault in ('local_shift', 'stale_rotation', 'other_reference'):
            inputs, _ = _frame_origin_inputs(model, converted, case, 'combined', nenv, fault)
            run = dict(case=case, frame='combined', nenv=nenv, fault=fault, rejected=[])
            _, actual = _frame_origin_execute(converted, inputs, run)
            for name, part in channels.items():
                if name.startswith('left_') and (fault != 'local_shift' or name == 'left_framepos'):
                    with pytest.raises(AssertionError, match=name):
                        _frame_origin_check(actual[:, part], combined[:, part], rule, name)
                    run['rejected'].append(name)
                else:
                    _frame_origin_check(actual[:, part], combined[:, part], rule, name)
            runs.append(run)


RULES = metrics.Tolerances.load()
ACTEARLY_LIMIT_XML = """
<mujoco>
  <option timestep="0.0625" gravity="0 0 0"/>
  <worldbody><body>
    <joint name="slide" type="slide"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator>
    <general joint="slide" gear="-1.5" gainprm="2" dyntype="{kind}" dynprm="0.125"
             ctrlrange="-0.5 0.75" actrange="-0.375 0.375" actearly="false"/>
    <motor joint="slide" gear="0.5" ctrllimited="false"/>
    <general joint="slide" gear="-1.5" gainprm="2" dyntype="{kind}" dynprm="0.125"
             ctrlrange="-0.5 0.75" actrange="-0.375 0.375" actearly="true"/>
  </actuator>
</mujoco>
"""


@pytest.fixture(scope='module', params=['integrator', 'filter', 'filterexact'])
def drives(request):
    source = mujoco.MjModel.from_xml_string(ACTEARLY_LIMIT_XML.format(kind=request.param))
    return request.param, source, loader.put_model(source).cast(np.float32)


def _launch(model, state, segment, kernels):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        assert launcher.run_segment(model, state, segment, device='trn') is state
    info = launcher.last_run()
    assert (info['device'], info['execution']) == ('trn', 'chip')
    assert info['kernel_module'] == ops.label(segment, 'kernel')
    events = info['launches']
    assert execute.call_count == len(events)
    assert [event['nenv'] for event in events] == [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    for event in events:
        assert event['executed'] == 'chip' and event['kernel'] == segment and event['seconds'] > 0
        stats = {key: event[key] for key in ('instructions', 'sbuf_peak')}
        assert kernels.setdefault(segment, stats) == stats
    return [event['seconds'] for event in events]


def _actearly_limit_compare(name, actual, expected):
    segment = 'integrate_euler' if name == 'act' else 'actuation'
    bounds = RULES.lookup(segment, name, 'float32')
    result = metrics.check_array(name, actual, expected, *bounds, 'float32')
    assert result.ok, result.line()
    return float(result.err / result.tol)


def _check_raw(state, ctrl, saved):
    from neuron_sim.runtime import device as _device

    assert ctrl.tobytes() == saved, 'caller ctrl changed'
    assert _device.read_field(state, 'ctrl').tobytes() == saved, 'resident ctrl changed'


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('sign', [1, -1])
def test_actearly_limit(drives, nenv, sign):
    from neuron_sim.runtime import device as _device

    kind, source, model = drives
    offset = np.arange(nenv, dtype=np.float32) / 1024
    rows = [mujoco.MjData(source) for _ in range(nenv)]
    for row, delta in zip(rows, offset, strict=True):
        row.act[:] = -sign * (.125 + delta)
        mujoco.mj_fwdPosition(source, row)
        mujoco.mj_fwdVelocity(source, row)
    data = loader.put_data(source, rows, model, np.float32)
    state = _device.upload(model, data)
    kernels, frames = {}, []
    for index, target in enumerate((sign * (2 + offset), sign * (.25 - offset), -sign * (2 + offset),
                                    .75, -.5, 0.)):
        ctrl = np.empty((nenv, 3), np.float32)
        ctrl[:, 0] = ctrl[:, 2] = target
        ctrl[:, 1] = (-1)**index * (1.25 + offset)
        saved = ctrl.tobytes()
        _device.write(state, 'ctrl', np.arange(nenv), ctrl, Recorder())
        _check_raw(state, ctrl, saved)
        before = _device.read_field(state, 'act')
        for row, act, raw in zip(rows, before, ctrl, strict=True):
            row.act[:] = act
            row.ctrl[:] = raw
            mujoco.mj_fwdActuation(source, row)
        times = {'actuation': _launch(model, state, 'actuation', kernels)}
        _check_raw(state, ctrl, saved)
        assert _device.read_field(state, 'act').tobytes() == before.tobytes()
        actual = {name: _device.read_field(state, name) for name in ('act_dot', 'actuator_force', 'qfrc_actuator')}
        expected = {name: np.stack([getattr(row, name) for row in rows]) for name in actual}
        ratios = {name: _actearly_limit_compare(name, actual[name], expected[name]) for name in actual}
        force, deriv = actual['actuator_force'], actual['act_dot']
        np.testing.assert_array_equal(deriv[:, 0], deriv[:, 1])
        np.testing.assert_array_equal(force[:, 1], ctrl[:, 1])
        np.testing.assert_array_equal(force[:, 0], 2 * before[:, 0])
        if index == 0:
            assert np.all(sign * (force[:, 2] - force[:, 0]) > 0)
        consumed = force.copy()
        consumed[:, ::2] = deriv if kind == 'integrator' else before + .125 * deriv
        clipped = ctrl.copy()
        clipped[:, ::2] = np.clip(ctrl[:, ::2], -.5, .75)
        error = np.abs(consumed.astype(np.float64) - clipped) / (1 + np.abs(clipped))
        ratios['consumed'] = float(error.max() / (16 * np.finfo(np.float32).eps))
        assert ratios['consumed'] <= 1
        for row in rows:
            mujoco.mj_Euler(source, row)
        times['integrate_euler'] = _launch(model, state, 'integrate_euler', kernels)
        _check_raw(state, ctrl, saved)
        actual['act'] = _device.read_field(state, 'act')
        expected['act'] = np.stack([row.act for row in rows])
        ratios['act'] = _actearly_limit_compare('act', actual['act'], expected['act'])
        np.testing.assert_array_equal(actual['act'][:, 0], actual['act'][:, 1])
        frames.append(dict(raw=ctrl[-1].tolist(), before=before[-1].tolist(), consumed=consumed[-1].tolist(),
                           chip={name: value[-1].tolist() for name, value in actual.items()},
                           mujoco={name: value[-1].tolist() for name, value in expected.items()},
                           max_ratio=ratios, seconds=times))


SEGMENTS = {'gyro': 'sensor_vel_frame', 'accelerometer': 'sensor_acc_frame'}
QUATS = {'base': '1 0 0 0', 'turn': '1 0 0 1', 'cycle': '1 1 1 1'}
MOUNTS = {
    'base': np.eye(3),
    'turn': np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    'cycle': np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
}
ORDERS = (tuple(QUATS), ('cycle', 'base', 'turn'))
NENV = 129


def _model(order):
    sites = ''.join(f'<site name="{name}" quat="{QUATS[name]}"/>' for name in order)
    gyros = order if order == ORDERS[0] else ('base', 'cycle', 'turn')
    sensors = ''.join(f'<gyro site="{gyro}"/><accelerometer site="{acc}"/>'
                      for gyro, acc in zip(gyros, reversed(order), strict=True))
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body pos=".25 -.5 .125"><freejoint/>
        <inertial pos="0 0 0" mass="1" diaginertia=".5 .5 .5"/>{sites}
      </body></worldbody><sensor><clock/>{sensors}</sensor></mujoco>''')


def _motion(mjm):
    rows = np.arange(NENV)
    scale = np.where(rows % 2, -1., 1.) * (1 + rows / 256)
    scale[0] = 0
    spin = np.eye(3)[rows % 3] * scale[:, None]
    force = np.eye(3)[(rows + 1) % 3] * (.75 * scale[:, None])
    sources = []
    for row in rows:
        data = mujoco.MjData(mjm)
        angle = .31 + row / 256
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        data.qpos[3:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        data.qvel[3:] = spin[row]
        data.xfrc_applied[1, :3] = rotation @ force[row]
        mujoco.mj_forward(mjm, data)
        assert data.flg_rnepost and not data.warning.number.any()
        assert np.all(data.site_xpos == data.xpos[1])
        sources.append(data)
    return sources, {'gyro': spin, 'accelerometer': force}


def _channels(mjm, kind):
    sensor_type = getattr(mujoco.mjtSensor, 'mjSENS_' + kind.upper())
    return {mjm.site(mjm.sensor_objid[index]).name: mjm.sensor_adr[index] + np.arange(3)
            for index in np.flatnonzero(mjm.sensor_type == sensor_type)}


def _sensor_axes_launch(model, entry):
    from tests.support import kernel_contract_checks as _testing

    view = _testing.resident_view(model, entry)
    previous = entry.sensordata
    for kind, segment in SEGMENTS.items():
        assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
        record = launcher.last_run()
        assert record['executed'] == 'chip' and not record['uploads']
        assert [(event['kernel'], event['executed'], event['nenv']) for event in record['launches']] == [
            (segment, 'chip', 128), (segment, 'chip', 1)]
        actual = view.read('sensordata')['sensordata']
        assert actual.dtype == np.float32
        yield kind, previous, actual, record['launches'][0]
        previous = actual


def _sensor_axes_compare(case, values):
    check, = runner.compare(case, {'sensordata': values}, TOLS, 'float32', 'float32')
    return check


def _formula_ratio(values, expected):
    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
    return float(np.max(np.abs(values - expected) / bound))


@pytest.fixture(scope='module')
def runs():
    results = []
    for order in ORDERS:
        mjm = _model(order)
        model = loader.put_model(mjm).cast(np.float32)
        sources, motion = _motion(mjm)
        entry = loader.put_data(mjm, sources, model, np.float32)
        entry.sensordata.fill(np.nan)
        entry.sensordata[:, 0] = -1 - np.arange(NENV)
        reference = np.stack([source.sensordata for source in sources])
        expected = [{'dense': {'sensordata': values}} for values in reference]
        cases, readings = {}, {}
        for kind, previous, actual, _event in _sensor_axes_launch(model, entry):
            segment = SEGMENTS[kind]
            seg = runner.seglib.get(segment)
            case = runner.Case(seg, segment, 'sensor_axes', 'axes.xml', None, NENV, 0, 0, 1,
                               mjm, mjm, [], expected, {})
            cases[segment] = case
            channels = _channels(mjm, kind)
            assert channels.keys() == MOUNTS.keys()
            owned = np.concatenate(list(channels.values()))
            np.testing.assert_array_equal(np.sort(owned), np.sort(seg.index(mjm)['sensordata']))
            other = np.setdiff1d(np.arange(mjm.nsensordata), owned)
            np.testing.assert_array_equal(actual[:, other], previous[:, other])
            check = _sensor_axes_compare(case, actual)
            assert check.ok and check.n == NENV * len(owned), check.line()
            readings[kind] = {site: actual[:, indices] for site, indices in channels.items()}
        results.append(SimpleNamespace(mjm=mjm, model=model, entry=entry, cases=cases,
                                       readings=readings, motion=motion))
    return results


@pytest.mark.parametrize('kind', SEGMENTS)
@pytest.mark.parametrize('site', MOUNTS)
def test_local_axes(runs, kind, site):
    for run in runs:
        values = run.readings[kind][site]
        expected = run.motion[kind] @ MOUNTS[site]
        assert np.linalg.matrix_rank(expected) == 3
        assert _formula_ratio(values, expected) <= 1
        np.testing.assert_array_equal(values[0], 0)


@pytest.mark.parametrize('kind', SEGMENTS)
def test_restore_by_site(runs, kind):
    first, reordered = runs
    for site in MOUNTS:
        np.testing.assert_array_equal(first.readings[kind][site], reordered.readings[kind][site])


@pytest.mark.parametrize('fault', ['first_site', 'inverse_mount'])
def test_reject_wrong_axes(runs, fault):
    for run in runs:
        axes = run.entry.site_xmat.copy()
        if fault == 'first_site':
            axes[:] = run.entry.site_xmat[:, :1]
        else:
            body = run.entry.site_xmat[:, run.mjm.site('base').id].reshape(-1, 3, 3)
            for site, mount in MOUNTS.items():
                axes[:, run.mjm.site(site).id] = (body @ mount.T).reshape(axes[:, 0].shape)
        for kind, _, actual, _ in _sensor_axes_launch(run.model, run.entry.replace(site_xmat=axes)):
            check = _sensor_axes_compare(run.cases[SEGMENTS[kind]], actual)
            assert not check.ok and check.kind == 'value' and check.err > check.tol, check.line()


POSITION = 'sensor_pos_frame'
VELOCITY = 'sensor_vel_frame'
SENSOR_INVERSE_FRAME_STAGES = {POSITION: ('pos', 'quat', 'xaxis', 'yaxis', 'zaxis'), VELOCITY: ('linvel', 'angvel')}
PAIRS = ('AB', 'BA')


@pytest.fixture(scope='module')
def sensor_inverse_frame_scene():
    declarations = ['<clock name="start"/>']
    for kind in ('pos', 'angvel', 'quat', 'xaxis', 'linvel', 'yaxis', 'zaxis'):
        for pair in PAIRS:
            declarations.append(f'<frame{kind} name="{pair}_{kind}" objtype="site" objname="{pair[0]}" '
                                f'reftype="site" refname="{pair[1]}"/>')
        declarations.append(f'<clock name="after_{kind}"/>')
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body><freejoint/><geom size=".09"/><site name="A" pos=".21 -.09 .16" quat="1 .1 -.3 .2"/></body>
      <body><freejoint/><geom size=".08"/><site name="B" pos="-.13 .19 .07" quat="1 -.2 .1 .16"/></body>
    </worldbody><sensor>{''.join(declarations)}</sensor></mujoco>''')
    slots = {}
    for index, (address, width) in enumerate(zip(model.sensor_adr, model.sensor_dim, strict=True)):
        slots[model.sensor(index).name] = slice(int(address), int(address + width))
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    rules = {stage: testing._entry(table, stage, '*', 'sensordata') for stage in SENSOR_INVERSE_FRAME_STAGES}
    report = dict(target='trn2', core=0, reference='same-row mj_forward and prescribed site motion',
                  timing='blocking session.execute seconds',
                  slots={key: [val.start, val.stop] for key, val in slots.items()},
                  kernels={}, runs=[])
    yield model, loader.put_model(model), slots, rules, report
    if path := os.getenv('SENSOR_INVERSE_FRAME_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _rotation(quat):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _sample(model, case, row):
    phase = row / 160
    base = np.array([-.4, .3 + phase, .7])
    delta = np.array([1.2 + phase, -.8, .45 - phase])
    drift = np.array([.6, -.4, .3 + phase])
    spin = np.array([.35 + phase, .7, -.5])
    extra_spin = np.zeros(3) if case == 'locked' else np.array([-.6, .25 + phase, .9])
    slip = np.array([.7, -.2 - phase, .5]) if case == 'mixed' else np.zeros(3)
    motions = [(base + delta, drift + np.cross(spin, delta) + slip, spin + extra_spin), (base, drift, spin)]
    data = mj.MjData(model)
    bases = []
    for index, (point, linear, angular) in enumerate(motions):
        quat = np.array(([1., .35 + phase, -.15, .24], [1., -.3, .42, .17 - phase])[index])
        quat /= np.linalg.norm(quat)
        body = _rotation(quat)
        offset = body @ model.site_pos[index]
        data.qpos.reshape(2, 7)[index] = np.r_[point - offset, quat]
        data.qvel.reshape(2, 6)[index] = np.r_[linear - np.cross(angular, offset), body.T @ angular]
        bases.append(body @ _rotation(model.site_quat[index]))
    mj.mj_forward(model, data)
    analytic = {}
    for obj, pair in enumerate(PAIRS):
        ref = 1 - obj
        point, linear, angular = motions[obj]
        origin, velocity, omega = motions[ref]
        project = bases[ref].T
        distance = point - origin
        relative = project @ bases[obj]
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, relative.ravel())
        analytic[pair] = dict(pos=project @ distance, quat=quat, xaxis=relative[:, 0], yaxis=relative[:, 1],
                              zaxis=relative[:, 2], angvel=project @ (angular - omega),
                              linvel=project @ (linear - velocity - np.cross(omega, distance)),
                              unrotated=distance, untransported=project @ (linear - velocity))
    return data, analytic


def _sensor_inverse_frame_check(actual, expected, rule, name):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    error = float(np.max(np.abs(actual - expected) / (np.abs(expected) + rule['floor'])))
    assert error <= rule['kernel'], f'{name}: {error} exceeds {rule["kernel"]}'
    return error


def _sensor_inverse_frame_reject_faults(actual, expected, analytic, slots, rules):
    rejected = []
    for pair, other in zip(PAIRS, reversed(PAIRS), strict=True):
        faults = {
            'no_rotation': (POSITION, 'pos', np.stack([sample[pair]['unrotated'] for sample in analytic])),
            'no_transport': (VELOCITY, 'linvel', np.stack([sample[pair]['untransported'] for sample in analytic])),
            'swapped_slots': (VELOCITY, 'linvel', actual[:, slots[other + '_linvel']]),
            'negated_reverse': (VELOCITY, 'angvel', -actual[:, slots[other + '_angvel']]),
        }
        for fault, (stage, kind, wrong) in faults.items():
            label = f'{pair}_{fault}'
            with pytest.raises(AssertionError, match=label):
                _sensor_inverse_frame_check(wrong.astype(np.float32), expected[:, slots[f'{pair}_{kind}']],
                                            rules[stage], label)
            rejected.append(label)
    return rejected


@pytest.mark.parametrize('nenv', [1, 128, 129])
@pytest.mark.parametrize('case', ['locked', 'rotation', 'mixed'])
def test_inverse_frame(sensor_inverse_frame_scene, case, nenv):
    from neuron_sim.runtime import device as _device

    model, converted, slots, rules, report = sensor_inverse_frame_scene
    rows, analytic = zip(*(_sample(model, case, row) for row in range(nenv)), strict=True)
    expected = np.stack([data.sensordata for data in rows])
    for pair in PAIRS:
        for kind in SENSOR_INVERSE_FRAME_STAGES[VELOCITY]:
            values = expected[:, slots[f'{pair}_{kind}']]
            stationary = case == 'locked' or (case == 'rotation' and pair == 'AB' and kind == 'linvel')
            rule = rules[VELOCITY]
            near_zero = np.max(np.abs(values), axis=1) <= rule['floor'] * rule['kernel']
            assert np.all(near_zero == stationary), (case, pair, kind)
    for row, data in enumerate(rows):
        data.sensordata[:] = -100 - row * model.nsensordata - np.arange(model.nsensordata)
    state = loader.put_data(model, list(rows), converted, dtype=np.float32)
    before = state.sensordata.copy()
    run = dict(case=case, nenv=nenv)
    for stage, kinds in SENSOR_INVERSE_FRAME_STAGES.items():
        state = launcher.run_segment(converted, state, stage, device='trn')
        record = launcher.last_run()
        assert record['execution'] == 'chip' and record['device'] == 'trn'
        launches = record['launches']
        assert [item['nenv'] for item in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]
        for item in launches:
            assert item['executed'] == 'chip' and item['kernel'] == stage and item['seconds'] > 0
        report['kernels'][stage] = {key: launches[0][key] for key in ('instructions', 'sbuf_peak')}
        run[stage] = dict(batches=[{key: item[key] for key in ('executed', 'nenv', 'seconds')} for item in launches])
        actual = _device.read_field(state, 'sensordata')
        untouched = np.ones(model.nsensordata, bool)
        for pair in PAIRS:
            errors = []
            independent = []
            for kind in kinds:
                name = f'{pair}_{kind}'
                part = slots[name]
                untouched[part] = False
                errors.append(_sensor_inverse_frame_check(actual[:, part], expected[:, part], rules[stage], name))
                values = np.stack([sample[pair][kind] for sample in analytic])
                if kind == 'quat':
                    values[np.sum(values * expected[:, part], axis=1) < 0] *= -1
                independent.append(_sensor_inverse_frame_check(actual[:, part], values, rules[stage], name))
            run[stage][pair] = dict(max_scaled_C=max(errors), max_scaled_analytic=max(independent))
        assert actual[:, untouched].tobytes() == before[:, untouched].tobytes()
        before = actual
    if case == 'mixed':
        run['rejected'] = _sensor_inverse_frame_reject_faults(actual, expected, analytic, slots, rules)
    report['runs'].append(run)


CHAIN = ('kinematics', 'com_pos', POS, 'com_vel', VEL)
SITE_MOTION_DERIVATIVE_TOLS = metrics.Tolerances.load()
STEP = 2.0**-17
XML = '''<mujoco><worldbody>
  <body pos=".25 -.125 .5">
    <joint axis="0 0 1"/><geom size=".125" mass="2"/>
    <site name="base" pos="-.125 .25 .125" quat=".5 .5 .5 .5"/>
    <body name="link" pos=".5 0 .125">
      <joint axis="0 0 1"/><geom size=".0625" mass="1"/>
      <site name="tip" pos=".375 .25 -.125" quat=".5 -.5 .5 .5"/>
    </body>
  </body>
</worldbody><sensor>
  <framelinvel name="relative_v" objtype="site" objname="tip" reftype="site" refname="base"/>
  <framepos name="world_p" objtype="site" objname="tip"/>
  <framelinvel name="world_v" objtype="site" objname="tip"/>
  <framepos name="relative_p" objtype="site" objname="tip" reftype="site" refname="base"/>
</sensor></mujoco>'''


@pytest.fixture(scope='module')
def site_motion_derivative_scene():
    mjm = mjref.round_model_f32(mj.MjModel.from_xml_string(XML))
    report = dict(target='trn2', device='trn', executed='chip', mujoco=mj.__version__, step=STEP,
                  replay='segment/* chip', trajectory='forward/* float32', kernels={}, runs=[],
                  replay_max_ratio={}, forward_max_ratio={}, timing='sum of session.execute seconds per stage')
    yield mjm, loader.put_model(mjm).cast(np.float32), report
    if path := os.getenv('SITE_MOTION_DERIVATIVE_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _slots(mjm):
    slots = {}
    for name in ('world_p', 'world_v', 'relative_p', 'relative_v'):
        index = mjm.sensor(name).id
        kind = mj.mjtSensor.mjSENS_FRAMEPOS if name.endswith('_p') else mj.mjtSensor.mjSENS_FRAMELINVEL
        assert mjm.sensor_type[index] == kind
        assert mjm.sensor_objtype[index] == mj.mjtObj.mjOBJ_SITE
        assert mjm.sensor_objid[index] == mjm.site('tip').id and mjm.sensor_dim[index] == 3
        if name.startswith('relative'):
            assert mjm.sensor_reftype[index] == mj.mjtObj.mjOBJ_SITE
            assert mjm.sensor_refid[index] == mjm.site('base').id
        else:
            assert mjm.sensor_refid[index] == -1
        start = mjm.sensor_adr[index]
        slots[name] = slice(start, start + 3)
    return slots


def _reference(mjm, pose, speed):
    data = mj.MjData(mjm)
    data.qpos[:], data.qvel[:] = pose, speed
    mj.mj_forward(mjm, data)
    tip = mjm.site('tip').id
    jac = np.empty((3, mjm.nv))
    mj.mj_jacSite(mjm, data, jac, None, tip)
    origin = np.empty_like(jac)
    mj.mj_jacBody(mjm, data, origin, None, mjm.site_bodyid[tip])
    positions = []
    for delta in (STEP, -STEP):
        moved = mj.MjData(mjm)
        moved.qpos[:] = data.qpos
        mj.mj_integratePos(mjm, moved.qpos, data.qvel, delta)
        mj.mj_forward(mjm, moved)
        positions.append(moved.sensor('world_p').data.copy())
    derivative = (positions[0] - positions[1]) / (2 * STEP)
    return data, jac @ data.qvel, derivative, jac[:, 1] * data.qvel[1], origin @ data.qvel


def _site_motion_derivative_check(field, actual, reference, stage='forward', level='float32'):
    result = metrics.check_array(field, actual, reference.astype(np.float64),
                                 *SITE_MOTION_DERIVATIVE_TOLS.lookup(stage, field, level),
                                 np.float64 if level == 'float64' else np.float32)
    assert result.ok and result.n, f'{stage}: {result.line()}'
    return float(result.err / result.tol)


def _peak(table, name, value):
    table[name] = max(table.get(name, 0.), float(value))


def _chain(model, mjm, entry, sources, report, run):
    from neuron_sim.runtime import device as _device

    state = _device.upload(model, entry)
    for stage in CHAIN:
        segment = segments.get(stage)
        replay = launcher.run_segment(model, entry, stage, device='reference')
        assert launcher.run_segment(model, state, stage, device='trn') is state
        record = launcher.last_run()
        events = record['launches']
        assert record['execution'] == 'chip' and record['device'] == 'trn'
        assert [event['nenv'] for event in events] == run['batches']
        for event in events:
            assert event['kernel'] == stage and event['executed'] == 'chip' and event['seconds'] > 0
        report['kernels'][stage] = dict(instructions=events[0]['instructions'], sbuf_peak=record['sbuf_peak'])
        run['seconds'][stage] += sum(event['seconds'] for event in events)
        actual = {field: _device.read_field(state, field) for field in segment.writes}
        for field, value in actual.items():
            ratio = _site_motion_derivative_check(field, value, getattr(replay, field), stage, 'chip')
            _peak(report['replay_max_ratio'], f'{stage}.{field}', ratio)
            reference = np.stack([getattr(source, field) for source in sources])
            if stage in (POS, VEL):
                indices = segment.index(mjm)[field]
                other = np.delete(np.arange(mjm.nsensordata), indices)
                assert value[:, other].tobytes() == entry.sensordata[:, other].tobytes()
                value, reference = value[:, indices], reference[:, indices]
            _peak(report['forward_max_ratio'], field, _site_motion_derivative_check(field, value, reference))
        entry = entry.replace(**actual)
    return entry.sensordata


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('angle', [.5, -.875])
def test_site_motion_derivative(site_motion_derivative_scene, nenv, angle):
    mjm, model, report = site_motion_derivative_scene
    slots = _slots(mjm)
    run = dict(nenv=nenv, angle=angle, batches=[min(128, nenv - start) for start in range(0, nenv, 128)],
               seconds=dict.fromkeys(CHAIN, 0.), max_abs={}, row0_world_velocity={}, rejected=[])
    phase = np.arange(nenv, dtype=np.float32) / 1024
    pose = np.stack((phase, angle + phase), axis=1)
    scale = 1 + phase
    parent = np.stack((scale, np.zeros_like(scale)), axis=1)
    child = parent[:, ::-1]
    for case, speed in [('rest', parent * 0), ('parent', parent), ('child', child),
                        ('mixed', parent + .75 * child), ('cancel', parent - child)]:
        for sign in ([1] if case == 'rest' else [1, -1]):
            entry = loader.make_data(model, nenv, np.float32).replace(qpos=pose, qvel=sign * speed)
            entry.sensordata[:] = -100 - np.arange(mjm.nsensordata)
            rows = [_reference(mjm, pos, vel) for pos, vel in zip(pose, entry.qvel, strict=True)]
            sources, *vectors = zip(*rows, strict=True)
            jac, derivative, no_parent, no_offset = map(np.stack, vectors)
            actual = _chain(model, mjm, entry, sources, report, run)
            expected = np.stack([source.sensordata for source in sources])
            for name, part in slots.items():
                _site_motion_derivative_check('sensordata', actual[:, part], expected[:, part])
                _peak(run['max_abs'], name, np.max(abs(actual[:, part] - expected[:, part])))
            velocity = actual[:, slots['world_v']]
            _site_motion_derivative_check('sensordata', velocity, jac)
            _site_motion_derivative_check('sensordata', jac, expected[:, slots['world_v']], VEL, 'float64')
            _site_motion_derivative_check('sensordata', derivative, jac, VEL, 'float64')
            _peak(run['max_abs'], 'chip_vs_jac', np.max(abs(velocity - jac)))
            _peak(run['max_abs'], 'chip_vs_derivative', np.max(abs(velocity - derivative)))
            _peak(run['max_abs'], 'jac_vs_C', np.max(abs(jac - expected[:, slots['world_v']])))
            _peak(run['max_abs'], 'derivative_vs_jac', np.max(abs(derivative - jac)))
            if sign == 1:
                positive = actual
            else:
                for name, part in slots.items():
                    factor = -1 if name.endswith('_v') else 1
                    _site_motion_derivative_check('sensordata', actual[:, part], factor * positive[:, part])
            if case == 'cancel':
                assert no_parent[0, 0] != 0 and jac[0, 0] == 0 and jac[0, 1] != 0
                assert abs(velocity[0, 0]) < abs(velocity[0, 1]) and sign * velocity[0, 1] > 0
            if case == 'mixed':
                for fault, wrong in [('no_parent', no_parent), ('no_offset', no_offset)]:
                    with pytest.raises(AssertionError, match='forward:'):
                        _site_motion_derivative_check('sensordata', velocity, wrong)
                    run['rejected'].append(f'{fault}:{sign}')
                    _peak(run['max_abs'], fault, np.max(abs(velocity - wrong)))
            run['row0_world_velocity'][f'{case}:{sign}'] = velocity[0].tolist()
    run['launches_per_stage'] = len(run['row0_world_velocity']) * len(run['batches'])
    report['runs'].append(run)


MOVING_FRAME_FIELDS = ('site_xpos', 'site_xmat', 'xquat', 'subtree_com', 'cdof', 'cvel')


@pytest.fixture(scope='module')
def moving_frame_scene():
    sensors = ['<clock name="guard"/>']
    for pair in ('A', 'AB', 'B', 'BA'):
        ref = '' if len(pair) == 1 else f'reftype="site" refname="{pair[1]}"'
        for kind in ('pos', 'linvel', 'quat', 'angvel'):
            sensors.append(f'<frame{kind} name="{pair}_{kind}" objtype="site" objname="{pair[0]}" {ref}/>')
        if not ref:
            sensors.append(f'<velocimeter name="{pair}_local" site="{pair}"/>')
            sensors.append(f'<gyro name="{pair}_gyro" site="{pair}"/>')
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body><freejoint/><geom size=".08"/><site name="A" pos=".25 -.17 .09" quat="1 .24 -.13 .08"/></body>
      <body><freejoint/><geom size=".09"/><site name="B" pos="-.16 .12 .23" quat="1 -.09 .16 .25"/></body>
    </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>''')
    slots = {model.sensor(index).name: slice(int(start), int(start + width))
             for index, (start, width) in enumerate(zip(model.sensor_adr, model.sensor_dim, strict=True))}
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    rules = {stage: testing._entry(table, stage, '*', 'sensordata') for stage in (POS, VEL, 'forward')}
    report = dict(target='trn2', core=0, dtype='float32', reference=f'MuJoCo {mj.__version__}',
                  timing='blocking session.execute seconds', metric='max abs(got-ref)/(abs(ref)+floor), kernel',
                  slots={key: [part.start, part.stop] for key, part in slots.items()}, kernels={}, runs=[])
    yield model, loader.put_model(model), slots, table, rules, report
    if path := os.getenv('MOVING_FRAME_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _moving_frame_launch(model, state, stage, report, run):
    result = launcher.run_segment(model, state, stage, device='trn')
    record = launcher.last_run()
    assert record['device'] == 'trn' and record['execution'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, state.nenv - row) for row in range(0, state.nenv, 128)]
    for item in launches:
        assert item['kernel'] == stage and item['executed'] == 'chip' and item['seconds'] > 0
        info = {key: item[key] for key in ('sbuf_peak', 'instructions')}
        assert report['kernels'].setdefault(stage, info) == info
        run['launches'].append({key: item[key] for key in ('kernel', 'executed', 'nenv', 'seconds')})
    return result


def _moving_frame_check(actual, expected, rule, name):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    error = float(np.max(np.abs(actual - expected) / (np.abs(expected) + rule['floor'])))
    assert error <= rule['kernel'], f'{name}: {error} > {rule["kernel"]}'
    return error


def _moving_frame_inputs(model, phase, sign, shift, drift):
    state = loader.make_data(model, len(phase), dtype=np.float32)
    for index, (position, quat, omega) in enumerate((
        ((-.6, .35, .7), (1., .12, -.14, .22), (.7, -.4, .85)),
        ((.85, -.31, .46), (1., -.17, .27, .08), (-.5, .9, -.3)),
    )):
        pose = state.qpos.reshape(-1, 2, 7)[:, index]
        speed = state.qvel.reshape(-1, 2, 6)[:, index]
        pose[:, :3] = position + phase * (index + 1) + shift
        rotation = quat + phase * np.array([0., .3, -.7, .5])
        pose[:, 3:] = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
        speed[:, :3] = drift
        speed[:, 3:] = sign * (1 + phase) * omega
    state.sensordata[:] = -100 - np.arange(state.sensordata.size).reshape(state.sensordata.shape)
    return state


def _forward(model, inputs):
    rows = []
    for position, velocity in zip(inputs.qpos, inputs.qvel, strict=True):
        data = mj.MjData(model)
        data.qpos[:] = position
        data.qvel[:] = velocity
        mj.mj_forward(model, data)
        rows.append(data)
    return rows


def _replay(model, fields, before, stage):
    data = mj.MjData(model)
    results = []
    for row, values in enumerate(before):
        for name, array in fields.items():
            target = getattr(data, name)
            target[:] = array[row].reshape(target.shape)
        if stage == POS:
            for site, body in enumerate(model.site_bodyid):
                mj.mju_mulQuat(data.site_xquat[site], data.xquat[body], model.site_quat[site])
        data.sensordata[:] = values
        (mj.mj_sensorPos if stage == POS else mj.mj_sensorVel)(model, data)
        results.append(data.sensordata.copy())
    return np.stack(results)


def _moving_frame_observe(scene, inputs, sign, translated):
    from neuron_sim.runtime import device as _device

    model, converted, slots, table, rules, report = scene
    rows = _forward(model, inputs)
    expected = np.stack([data.sensordata for data in rows])
    run = dict(nenv=inputs.nenv, sign=sign, translated=translated, launches=[], fields={}, same_input={}, forward={})
    report['runs'].append(run)
    state = inputs
    before = inputs.sensordata.copy()
    fields = {}
    for stage in ('kinematics', 'com_pos', POS, 'com_vel', VEL):
        state = _moving_frame_launch(converted, state, stage, report, run)
        if stage not in (POS, VEL):
            continue
        for name in (MOVING_FRAME_FIELDS[:-1] if stage == POS else ('cvel',)):
            fields[name] = _device.read_field(state, name)
            reference = np.stack([getattr(data, name) for data in rows]).reshape(fields[name].shape)
            rule = testing._entry(table, 'forward', '*', name)
            run['fields'][name] = _moving_frame_check(fields[name], reference, rule, name)
        replay = _replay(model, fields, before, stage)
        actual = _device.read_field(state, 'sensordata')
        untouched = np.ones(model.nsensordata, bool)
        for name, part in slots.items():
            if name == 'guard' or name.endswith(('_pos', '_quat')) != (stage == POS):
                continue
            untouched[part] = False
            run['same_input'][name] = _moving_frame_check(actual[:, part], replay[:, part], rules[stage], name)
            run['forward'][name] = _moving_frame_check(actual[:, part], expected[:, part], rules['forward'], name)
        assert actual[:, untouched].tobytes() == before[:, untouched].tobytes()
        before = actual
    if translated and inputs.nenv == 129:
        _moving_frame_reject_faults(scene, state, fields, expected, run)
    return actual, fields['site_xmat'].astype(np.float64), run


def _moving_frame_reject_faults(scene, state, fields, expected, run):
    from neuron_sim.runtime import device as _device

    _, converted, slots, _, rules, report = scene
    run['rejected'] = {}
    for fault, body, names in (('omit_reference_translation', 2, ('AB_linvel', 'B_linvel')),
                               ('omit_eccentric_velocity', 1, ('AB_linvel', 'A_linvel', 'A_local'))):
        velocity = fields['cvel'].copy()
        if fault == 'omit_reference_translation':
            velocity[:, body, 3:] = 0
        else:
            offset = fields['site_xpos'][:, 0] - fields['subtree_com'][:, body]
            velocity[:, body, 3:] -= np.cross(velocity[:, body, :3], offset)
        _device.write(state, 'cvel', np.arange(state.nenv), velocity, Recorder())
        state = _moving_frame_launch(converted, state, VEL, report, run)
        wrong = _device.read_field(state, 'sensordata')
        run['rejected'][fault] = {}
        for name in names:
            part = slots[name]
            with pytest.raises(AssertionError, match=f'{name}:') as failure:
                _moving_frame_check(wrong[:, part], expected[:, part], rules['forward'], name)
            run['rejected'][fault][name] = str(failure.value).splitlines()[0]
        for name in ('A_angvel', 'B_angvel', 'AB_angvel', 'BA_angvel'):
            part = slots[name]
            _moving_frame_check(wrong[:, part], expected[:, part], rules['forward'], name)


@pytest.mark.parametrize('nenv', [1, 128, 129])
@pytest.mark.parametrize('sign', [1, -1])
def test_common_translation(moving_frame_scene, nenv, sign):
    _, converted, slots, _, rules, _ = moving_frame_scene
    phase = np.arange(nenv)[:, None] / 512
    shift = np.array([.5, -.25, .375]) + phase
    drift = np.array([.75, -.625, .5]) - phase
    baseline, bases, _ = _moving_frame_observe(moving_frame_scene, _moving_frame_inputs(converted, phase, sign, 0, 0),
                                               sign, False)
    moving, _, run = _moving_frame_observe(moving_frame_scene, _moving_frame_inputs(converted, phase, sign, shift, drift),
                                           sign, True)
    run['translation_law'] = {}
    for name, part in slots.items():
        if name == 'guard':
            continue
        pair, kind = name.split('_')
        delta = 0
        if len(pair) == 1:
            if kind == 'pos':
                delta = shift
            elif kind == 'linvel':
                delta = drift
            elif kind == 'local':
                delta = np.einsum('eji,ej->ei', bases[:, 'AB'.index(pair)], drift)
        stage = POS if kind in ('pos', 'quat') else VEL
        reference = baseline[:, part].astype(np.float64) + delta
        run['translation_law'][name] = _moving_frame_check(moving[:, part], reference, rules[stage], name)


TWO_DATA_XML = '''<mujoco><option timestep="0.0625"/><worldbody><body>
  <joint name="slide" type="slide" axis="1 0 0"/><geom size=".1"/>
</body></worldbody><actuator><general joint="slide" gear="2" dyntype="integrator"
  actearly="true" gainprm="2" biastype="affine" biasprm="0 -1 -.5"/></actuator></mujoco>'''
TWO_DATA_STAGES = ('transmission', 'velocity', 'actuation', 'integrate_euler')
TWO_DATA_FIELDS = ('qpos', 'qvel', 'ctrl', 'act', 'time', 'qacc', 'actuator_length', 'actuator_moment',
                   'actuator_velocity', 'act_dot', 'actuator_force', 'qfrc_actuator', 'qacc_warmstart')
CASES = [(order, left, right) for order in ('ABA', 'BAB')
         for left, right in ((1, 1), (128, 128), (129, 129), (128, 129), (129, 259))]
TWO_DATA_RULES = metrics.Tolerances.load().for_model('*')


@cache
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(TWO_DATA_XML)).cast(np.float32)


def payload(owner, size, turn):
    rows = np.arange(size, dtype=np.float32)[:, None] / 1024
    sign = 1 if owner == 'A' else -1
    return dict(ctrl=sign * (rows + turn + .25), qvel=sign * (rows - turn * .5 - .125))


def resident(owner, size):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    data = loader.make_data(model(), size, np.float32)
    data.qpos[:] = (1 if owner == 'A' else -1) * (1 + np.arange(size)[:, None] / 512)
    data.act[:] = data.qpos / 4
    data.qacc[:] = data.qpos / 2
    data.time[:] = data.qpos[:, 0] + 2
    view = _testing.resident_view(model(), data)
    assert isinstance(view._data, _device.DeviceData) and view._model is model()
    return view, {name: getattr(data, name).copy() for name in TWO_DATA_FIELDS}


def closed_form(segment, state):
    if segment == 'transmission':
        length = 2 * state['qpos']
        return dict(actuator_length=length, actuator_moment=np.full_like(length[:, :, None], 2))
    if segment == 'velocity':
        return dict(actuator_velocity=state['actuator_moment'][:, :, 0] * state['qvel'])
    if segment == 'actuation':
        force = 2 * (state['act'] + state['ctrl'] / 16) - state['actuator_length'] - state['actuator_velocity'] / 2
        return dict(act_dot=state['ctrl'], actuator_force=force, qfrc_actuator=2 * force)
    assert segment == 'integrate_euler'
    velocity = state['qvel'] + state['qacc'] / 16
    return dict(qvel=velocity, qpos=state['qpos'] + velocity / 16, time=state['time'] + 1 / 16,
                act=state['act'] + state['act_dot'] / 16, qacc_warmstart=state['qacc'])


def exact(actual, expected):
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype == np.float32 and actual[name].shape == value.shape
        assert actual[name].tobytes() == value.tobytes(), name


def refs(data):
    return {(name, index): tensor.tensor_ref for name, batches in data.tensors.items()
            for index, tensor in enumerate(batches) if tensor is not None} | {
        ('spare', name, index): tensor.tensor_ref for (name, index), tensor in data.spare.items()}


def isolated(views):
    seen = set()
    for view in views.values():
        for ref in refs(view._data).values():
            assert id(ref) not in seen, 'shared buffer'
            seen.add(id(ref))


class Trace:
    def __init__(self, monkeypatch):
        from neuron_sim.runtime import device as _device

        self.events = []
        self.builds = {}
        self.steps = []
        self.resources = {}
        self.max_ratio = {}
        self.executables = []
        _, session = _device._runtime()
        cache_method = type(model()).cache

        def observe_cache(instance, *args, **kwargs):
            result = cache_method(instance, *args, **kwargs)
            if isinstance(result, _device._Executable):
                assert instance is model()
                self.executables.append(result)
            return result

        monkeypatch.setattr(type(model()), 'cache', observe_cache)

        def observe(method, kind):
            def call(runtime, *args, **kwargs):
                result = method(runtime, *args, **kwargs)
                self.events.append((kind, args))
                return result
            return call

        for method, kind in (('execute', 'chip'), ('tensor_write_from_pybuffer', 'in'),
                             ('tensor_read_to_pybuffer', 'out')):
            monkeypatch.setattr(type(session), method, observe(getattr(type(session), method), kind))
        monkeypatch.setattr(launcher, '_recorder', None)

    def exchange(self, view, kind, values=None):
        self.events.clear()
        before = view.accounting()
        result = view.read(*TWO_DATA_FIELDS) if kind == 'out' else view.write(**values)
        after = view.accounting()
        expected = []
        data = view._data
        for name in TWO_DATA_FIELDS if kind == 'out' else values:
            batches = data.tensors[name]
            stride = int(np.prod(data.fields[name][0])) * 4
            if kind == 'out':
                expected.extend((id(batch.tensor_ref), stride * 128) for batch in batches)
            else:
                for row in range(data.nenv):
                    expected.append((id(batches[row // 128].tensor_ref), stride, row % 128 * stride))
                    if row == 0 and (tail := data.nenv % 128):
                        expected.append((id(batches[-1].tensor_ref), stride * (128 - tail), stride * tail))
        assert all(event == kind for event, _ in self.events)
        assert [(id(ref), buf.nbytes, *offset) for _, (ref, buf, *offset) in self.events] == expected
        count = after['copies'][kind] - before['copies'][kind]
        size = after['totals']['bytes_' + kind] - before['totals']['bytes_' + kind]
        assert (count, size) == (len(expected), sum(item[1] for item in expected))
        self.steps[-1].append([kind, count, size])
        return result

    def launch(self, view, segment):
        from neuron_sim.runtime import conv as _conv, device as _device

        data = view._data
        before = refs(data)
        self.events.clear()
        launcher.set_recorder(view._recorder)
        assert launcher.run_segment(model(), data, segment, device='trn') is data
        info = launcher.last_run()
        assert (info['execution'], info['device'], info['segment']) == ('chip', 'trn', segment)
        assert info['uploads'] == info['bytes_in'] == 0
        (resident_build,) = self.executables
        self.executables.clear()
        executable, sources, targets = resident_build
        rows = []
        after = refs(data)
        allocations = _device.last_allocations()
        events = zip(self.events, info['launches'], allocations, strict=True)
        for index, (event, launch, allocation) in enumerate(events):
            kind, (program, inputs, outputs) = event
            assert kind == launch['executed'] == 'chip' and program is executable.model_ref
            assert self.builds.setdefault((segment, data.nenv), program) is program
            assert launch['kernel'] == allocation['kernel'] == segment
            assert np.isfinite(launch['seconds']) and launch['seconds'] >= 0
            assert inputs.keys() == sources.keys() and outputs.keys() == targets.keys()
            for port, name in sources.items():
                assert inputs[port] is before[name, index], name
            for port, name in targets.items():
                assert outputs[port] is after[name, index], name
                if name in sources.values():
                    assert after['spare', name, index] is before[name, index]
                    if ('spare', name, index) in before:
                        assert outputs[port] is before['spare', name, index]
                else:
                    assert outputs[port] is before[name, index]
            rows.append(launch['nenv'])
            resource = dict(instructions=launch['instructions'], sbuf_peak=launch['sbuf_peak'],
                            sbuf_allocated=allocation['sbuf_allocated'])
            assert allocation['nenv'] == launch['nenv']
            assert 0 < resource['sbuf_peak'] <= _conv.CAPACITY
            assert 0 < resource['sbuf_allocated'] <= _conv.CAPACITY
            assert sum(resource['instructions'].values()) > 0
            assert self.resources.setdefault(segment, resource) == resource
        assert rows == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
        self.steps[-1].append([segment, rows])


def run(trace, sizes, order, baseline=None):
    views, states, history = {}, {}, {}
    for owner, size in sizes.items():
        views[owner], states[owner] = resident(owner, size)
        history[owner] = []
    isolated(views)
    saved = []
    for owner in order:
        view, state = views[owner], states[owner]
        turn = len(history[owner]) + 1
        trace.steps.append([owner, turn])
        peers = {key: refs(other._data) for key, other in views.items() if key != owner}
        values = payload(owner, sizes[owner], turn)
        original_refs = refs(view._data)
        trace.exchange(view, 'in', values)
        assert refs(view._data) == original_refs
        state.update(values)
        exact(trace.exchange(view, 'out'), state)
        frame = {}
        for segment in TWO_DATA_STAGES:
            expected = closed_form(segment, state)
            trace.launch(view, segment)
            isolated(views)
            actual = trace.exchange(view, 'out')
            for name, value in expected.items():
                floor, tol = TWO_DATA_RULES.lookup(segment, name, 'chip')
                check = metrics.check_array(name, actual[name], value, floor, tol, 'float32')
                assert check.ok, check.line()
                trace.max_ratio[name] = max(trace.max_ratio.get(name, 0.), float(check.err / tol))
            exact(actual, {name: value for name, value in state.items() if name not in expected})
            state.update({name: actual[name].copy() for name in expected})
            frame[segment] = actual
            saved.append((actual, {name: value.copy() for name, value in actual.items()}))
            if baseline is not None:
                exact(actual, baseline[owner][turn - 1][segment])
            for key, buffers in peers.items():
                assert refs(views[key]._data) == buffers
                exact(trace.exchange(views[key], 'out'), states[key])
        history[owner].append(frame)
    for actual, original in saved:
        exact(actual, original)
    return history


def measure(order, left, right):
    with pytest.MonkeyPatch.context() as monkeypatch:
        trace = Trace(monkeypatch)
        sizes = dict(A=left, B=right)
        baseline = {}
        for owner, size in sizes.items():
            baseline.update(run(trace, {owner: size}, owner * order.count(owner)))
        run(trace, sizes, order, baseline)
        assert len(trace.builds) == len(TWO_DATA_STAGES) * len(set(sizes.values()))
        return dict(order=order, sizes=sizes, steps=trace.steps), trace.resources, trace.max_ratio


@pytest.mark.parametrize('fault', ['swap', 'redirect', 'stale'])
def test_reject_wrong_owner(fault, monkeypatch):
    from neuron_sim.runtime import device as _device

    trace = Trace(monkeypatch)
    first, initial = resident('A', 129)
    second, _ = resident('B', 129)
    trace.steps.append([])
    if fault == 'swap':
        left, right = first._data.tensors, second._data.tensors
        left['qpos'], right['qpos'] = right['qpos'], left['qpos']
        with pytest.raises(AssertionError, match='qpos'):
            exact(first.read('qpos'), {'qpos': initial['qpos']})
    elif fault == 'redirect':
        second._data.tensors['actuator_velocity'] = first._data.tensors['actuator_velocity']
        second.write(**payload('B', 129, 1))
        trace.launch(second, 'transmission')
        trace.launch(second, 'velocity')
        with pytest.raises(AssertionError, match='actuator_velocity'):
            exact(first.read('actuator_velocity'), {'actuator_velocity': initial['actuator_velocity']})
    else:
        first.write(**payload('A', 129, 1))
        trace.launch(first, 'transmission')
        trace.launch(first, 'velocity')
        trace.launch(first, 'actuation')
        second.write(**payload('B', 129, 1))
        trace.launch(second, 'transmission')
        trace.launch(second, 'velocity')
        original = _device._input

        def stale(data, name, index, transfers):
            return original(first._data if name == 'ctrl' else data, name, index, transfers)

        monkeypatch.setattr(_device, '_input', stale)
        with pytest.raises(AssertionError, match='ctrl'):
            trace.launch(second, 'actuation')
        exact(second.read('act_dot'), {'act_dot': first.read('ctrl')['ctrl']})


MODELS = {SPHERE: 'quadruped', capsule.SEGMENT: 'rotated slope', convex.SEGMENT: 'box and mesh'}
small = capsule.small
xml = convex.xml


def workload(segment, cap=None):
    from tests.support import kernel_contract_checks as _testing

    if segment == SPHERE:
        return _testing.fixture(segment, 'quadruped', 128, 0)
    if segment == capsule.SEGMENT:
        model, data, _ = capsule._slope()
        return model, data
    mjm, model = convex.scene(np.float32, cap)
    states = testing.states(mjm, 4, 17)
    for state, heights in zip(states, [(.28, .24), (.31, 2.), (2., .26), (2., 2.)], strict=True):
        state.qpos[:3] = [-.07, .04, heights[0]]
        state.qpos[7:10] = [.12, -.03, heights[1]]
    data = loader.put_data(mjm, testing.staged(mjm, states, 'mj_kinematics'), model, np.float32)
    data.cand_dist[:] = -.5
    data.cand_frame[:] = 17.
    data.cand_pos[:] = 23.
    data.pair_hit[:] = False
    return model, data


def benchmark(segment, fixed=None):
    from tests.support import kernel_contract_checks as _testing

    model, data = workload(segment)
    expected = launcher.run_segment(model, data, segment, device='reference')
    assert expected.ncon.max() > 0
    kernel = _testing._module(segment).build(model)
    assert kernel.output_names == kernel.writes
    names = tuple('initial_' + key for key in kernel.input_names)
    with patch('tests.support.chip_probe.resources', segment_resources):
        probe = Probe(replace(kernel, input_names=names))
    probe.stats.update(live_sbuf_bytes_per_partition=kernel.sbuf_peak,
                       build_sbuf_bytes_per_partition=kernel.sbuf_slot_bytes)
    runs = {}
    for size in SIZES:
        rows = np.arange(size) % data.nenv
        inputs = [getattr(data, key)[rows] for key in kernel.input_names]
        want = {key: getattr(expected, key)[rows] for key in kernel.writes}
        got = repeat(probe, size, inputs, [np.zeros_like(value) for value in want.values()])
        _testing.assert_kernel_fields(segment, 'quadruped' if segment == SPHERE else '*', got, want)
        if fixed is not None:
            batches = size // 128
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            assert len(times) == 1000
            runs[str(size)] = dict(launches=len(times), launches_per_step=batches, median_launch_us=median(times),
                                   fixed_us=fixed, fixed_fraction=fixed / median(times),
                                   us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, model=MODELS[segment], runs=runs)


def check_model(segment, path):
    from tests.support import kernel_contract_checks as _testing

    for size, group in ((128, 1), (256, 2)):
        _testing.check_against_reference(segment, str(path), size, group, 42, device='trn')
    _testing.check_padding(segment, str(path), device='trn')


def test_capsule(small):
    check_model(capsule.SEGMENT, small)


def test_capsule_contacts(monkeypatch, tmp_path):
    def on_chip(model, data, folder):
        from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel
        from tests.support import kernel_contract_checks as _testing

        return _testing._outputs(model, data, kernel.build(model), device='trn')

    monkeypatch.setattr(capsule, '_compiled', on_chip)
    capsule.test_compiled_outputs(tmp_path, monkeypatch)
    capsule.test_parallel_face(tmp_path, monkeypatch)


def test_convex(xml):
    check_model(convex.SEGMENT, xml)


@pytest.mark.parametrize('segment', [capsule.SEGMENT, convex.SEGMENT])
def test_empty_family(segment):
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, np.float32)
    data.flags[:] = np.arange(7)
    kernel = _testing._module(segment).build(model)
    got = _testing._outputs(model, data, kernel, device='trn')
    _testing.assert_kernel_fields(segment, '*', got, {key: getattr(data, key) for key in kernel.writes})


@pytest.mark.parametrize('cap', [None, 2, 0])
def test_mixed(cap):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = workload(convex.SEGMENT, cap)
    got = _testing._outputs(model, data, kernel.build(model), device='trn')
    convex._compare(data.replace(**got), convex.numpy_ref.run(model, data))
    np.testing.assert_array_equal(got['cand_pos'][:, :4], data.cand_pos[:, :4])


@pytest.mark.parametrize('columns', [2, 3])
def test_flat_translations(columns):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    terrain, box = ('1 1 1 1', '.5 .375 .25') if columns == 2 else ('1 .5 .25 .5', '.44 .38 .22')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="land" size="{terrain}" nrow="2" ncol="{columns}"/></asset>
      <worldbody><geom type="hfield" hfield="land"/><body><freejoint/>
      <geom type="box" size="{box}"/></body></worldbody></mujoco>''')
    positions = (np.random.default_rng(1).uniform([-.4, -.4, .04], [.4, .4, .22], size=(128, 3)) if columns == 2
                 else [(0., 0., .1), (.125, -.1875, .125), (.1, -.2, .125), (.45, -.45, .15)])
    model, data, _ = convex._poses(mjm, positions)
    got = _testing._outputs(model, data, kernel.build(model), device='trn')
    convex._compare(data.replace(**got), convex.numpy_ref.run(model, data))
    if columns == 3:
        assert got['ncon'][2] == 4


def test_convex_contacts(xml, monkeypatch):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = testing.model(xml)
    positions = [(0, 0, .125), (.125, -.1875, .125), (.1, -.2, .125)] if xml.stem == 'flat' else [
        (-.07, .04, .28), (.68, .04, .31), (.12, -.03, .24)]
    model, data, poses = convex._poses(mjm, [*positions, (2., 0., .1)])
    fields = _testing._outputs(model, data, kernel.build(model), device='trn')
    actual = data.replace(**fields)
    convex._compare(actual, convex.numpy_ref.run(model, data))
    assert actual.ncon[0] > 0 and actual.ncon[-1] == 0
    refs = [mjref.contacts(mjm, state) for state in testing.staged(mjm, poses, 'mj_collision')]
    result = metrics.match_contacts(mjm, refs, loader.get_data(model, actual), convex.SEGMENT,
                                    metrics.Tolerances.load(), 'kernel', np.float32, family='hfield_convex')
    errors = [item.line() for item in result.results if not item.ok]
    assert not errors, errors


def collect():
    measure = gate.measure
    records = []

    def observed(sim, nenv, required):
        poses = sim.read('qpos')['qpos']
        sample = measure(sim, nenv, required)
        actual = sim.read(*groove.OUTPUTS, 'nc_contact_cand')
        sample['match_contacts'] = groove.match(poses, actual)
        sample['poses'] = poses[:, :3].tolist()
        records.append((poses, actual))
        return sample

    module = ('kernel', groove.SEGMENT)
    previous = registry._PROVIDED.get(module)
    try:
        with patch.object(gate, 'measure', observed):
            report = gate.run(groove.CAPABILITY, groove.__name__)
    finally:
        launcher.set_recorder(None)
        if previous is None:
            registry._PROVIDED.pop(module, None)
    return report, records


@pytest.fixture(scope='module')
def nonconvex_capability_run():
    return collect()


@pytest.mark.parametrize('level', ['3', '4'])
def test_resident_frames(nonconvex_capability_run, level):
    report, records = nonconvex_capability_run
    assert len(records) == 10
    check_frames(report['project_specific']['groove'], level, report['seed'])


def check_frames(recorded, level, seed):
    result = recorded['levels'][level]
    assert result['warmup_allocations']['bytes'] > 0 and result['warmup_allocations']['tensors'] > 0
    assert len(result['frames']) == 5
    inputs = groove.trajectories(seed)
    assert recorded['input_sha256'] == {name: gate.digest(value) for name, value in inputs.items()}
    assert recorded['nenv'] == len(inputs['time'])
    for sample in result['frames']:
        gate.check_step(sample, recorded['nenv'], [groove.SEGMENT])
        step, = (step for step in sample['plan']['steps'] if step['segment'] == groove.SEGMENT)
        launch, = step['launches']
        assert launch['kernel'] == groove.SEGMENT
        assert sample['accounting']['totals']['bytes_out'] == 0
        assert set(sample['checks']) == set(groove.OUTPUTS)
        contacts = sample['match_contacts']
        assert contacts['replay_sources'] == recorded['nenv']
        results = contacts['results']
        assert {'contact_set', 'contact_dist', 'contact_pos', 'contact_frame'} <= {row['field'] for row in results}
        assert all(row['ok'] for row in results)
        for name, value in inputs.items():
            assert sample['entry_sha256'][name] == gate.digest(value)
        np.testing.assert_array_equal(sample['poses'], inputs['qpos'][:, :3])
        _, refs, _ = groove.snapshots(inputs['qpos'])
        assert contacts['c_children'] == [ref['geom'][:, 1].tolist() for ref in refs]
        source_hash = gate.digest(np.asarray(contacts['source'], np.int32))
        assert source_hash == sample['checks']['nc_contact_geom']['actual_sha256']
        engine = groove.pieces()
        for source, child, legal in zip(contacts['source'], contacts['children'], contacts['c_children'], strict=True):
            assert child in (legal or [-1])
            if legal:
                assert source == [engine.ngeom - 1, child]
                assert engine.geom_source[source].tolist() == [1, 0]
        inputs['qpos'][:, :3] += inputs['qvel'][:, :3] * groove.DT
        inputs['time'] += groove.DT


def test_seams_and_reentry(nonconvex_capability_run):
    report, _ = nonconvex_capability_run
    for result in report['project_specific']['groove']['levels'].values():
        frames = [sample['match_contacts'] for sample in result['frames']]
        paths = list(zip(*(frame['children'] for frame in frames), strict=True))
        assert (0, 0, -1, 2, 2) in paths and (2, 2, -1, 0, 0) in paths
        assert (0, -1, -1, -1, 2) in paths and (2, -1, -1, -1, 0) in paths
        assert (-1,) * len(frames) in paths
        for first, last in [(1, 0), (1, 2)]:
            assert any(path[:2] == (first, first) and path[3:] == (last, last)
                       and set(frames[2]['c_children'][env]) == {first, last}
                       and path[2] in (first, last) for env, path in enumerate(paths))


def test_float64_same_entries(nonconvex_capability_run):
    expanded, model = groove.load(groove.XML)
    state = mujoco.MjData(expanded)
    for poses, _ in nonconvex_capability_run[1]:
        data = loader.make_data(model, len(poses), np.float64)
        for env, pose in enumerate(poses):
            state.qpos[:] = pose
            mujoco.mj_forward(expanded, state)
            data.geom_xpos[env] = state.geom_xpos
            data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        output = launcher.run_segment(model, data, 'nonconvex_contacts', device='reference')
        actual = {'nc_' + name: getattr(output, name) for name in groove.PORTS.writes}
        assert not groove.match(poses.astype(np.float64), actual)['replay_sources']


def test_either_seam_witness(nonconvex_capability_run):
    poses, actual = deepcopy(nonconvex_capability_run[1][2])
    _, refs, _ = groove.snapshots(poses)
    seams = 0
    for env, ref in enumerate(refs):
        if len(ref['geom']) == 2:
            seams += 1
            first, second = ref['geom'][:, 1]
            current = actual['nc_contact_cand'][env, 0]
            actual['nc_contact_cand'][env, 0] = second if current == first else first
            actual['nc_contact_geom'][env, 0, 1] = actual['nc_contact_cand'][env, 0]
    assert seams == 2
    groove.match(poses, actual)


def test_false_hull(nonconvex_capability_run):
    poses, actual = deepcopy(nonconvex_capability_run[1][2])
    env, = np.flatnonzero(np.all(poses[:, :3] == [1.5, 2.5, .5], axis=1))
    hull = mujoco.MjModel.from_xml_string(groove.scene())
    state = mujoco.MjData(hull)
    state.qpos[:] = poses[env]
    mujoco.mj_forward(hull, state)
    assert state.ncon == 1 and state.contact.dist[0] < 0 and actual['nc_ncon'][env] == 0
    actual['nc_ncon'][env] = state.ncon
    with pytest.raises(ValueError, match='contact count'):
        groove.match(poses, actual)


@pytest.mark.parametrize('field,error', [('geom', 'piece identity'), ('cand', 'wrong child'),
                                         ('pos', 'contact_'), ('frame', 'contact_'), ('dist', 'contact_')])
def test_corrupt_witness(nonconvex_capability_run, field, error):
    poses, actual = deepcopy(nonconvex_capability_run[1][0])
    env = np.flatnonzero(actual['nc_contact_cand'][:, 0] == 2)[0]
    target = actual['nc_contact_' + field]
    if field == 'geom':
        target[env, 0] = [groove.pieces().ngeom - 1, 0]    # a piece of the right source, not the chosen one
    elif field == 'cand':
        target[env, 0] = 0
    elif field == 'pos':
        target[env, 0, 0] += 1
    elif field == 'dist':
        target[env, 0] -= .1
    else:
        target[env, 0, 0] *= -1
    with pytest.raises(ValueError, match=error):
        groove.match(poses, actual)


def test_missing_launch(nonconvex_capability_run):
    sample = deepcopy(nonconvex_capability_run[0]['project_specific']['groove']['levels']['4']['frames'][0])
    step = sample['plan']['steps'].pop()
    assert step['segment'] == groove.SEGMENT
    with pytest.raises(ValueError, match='missing chip launches'):
        gate.check_step(sample, len(sample['poses']), [groove.SEGMENT])


def trajectory_record(report):
    assert report['levels'] == ['3', '4'] and not report['segment_records']
    case, = report['project_specific']
    recorded = report['project_specific'][case]
    return dict(kind='nonconvex_contact_trajectory', capability=report['capability'],
                case_module=report['case_module'], case=case, seed=report['seed'],
                device=recorded['device'], nenv=recorded['nenv'], input_sha256=recorded['input_sha256'],
                required_segments=recorded['required_segments'], levels=recorded['levels'])


def test_record_roundtrip(nonconvex_capability_run, tmp_path):
    path = tmp_path / 'nonconvex_capability.json'
    recorded = trajectory_record(nonconvex_capability_run[0])
    path.write_text(json.dumps(recorded, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    report = json.loads(path.read_text(encoding='utf-8'))
    frames = [sample for level in ('3', '4') for sample in report['levels'][level]['frames']]
    for sample, (poses, actual) in zip(frames, nonconvex_capability_run[1], strict=True):
        assert sample['entry_sha256']['qpos'] == gate.digest(poses)
        for field, check in sample['checks'].items():
            assert check['actual_sha256'] == gate.digest(actual[field])


FAMILIES = {'connect': (3, [0]), 'weld': (6, [1]), 'joint': (1, [2, 3]), 'tendon': (1, [4, 5])}


@pytest.fixture(scope='module', params=(3, 4))
def measured(request, tmp_path_factory):
    level = request.param
    report = sequence.collect(level)
    path = sequence.write(report, tmp_path_factory.mktemp('equality'))
    return json.loads(path.read_text())


def check_response(report, family):
    model = mujoco.MjModel.from_xml_string(report['source'])
    source = model.equality(family).id
    width, dofs = FAMILIES[family]
    for frame in report['frames']:
        actual = {name: np.asarray(value) for name, value in frame['actual'].items()}
        for env in range(report['nenv']):
            rows = (actual['efc_id'][env] == source) & actual['efc_active'][env]
            assert rows.sum() == width
            jacobian = actual['efc_J'][env, rows].astype(np.float32)
            np.testing.assert_array_equal(np.flatnonzero(jacobian.any(axis=0)), dofs)
            force = actual['efc_force'][env, rows].astype(np.float32)
            projected = (force @ jacobian)[dofs]
            assert projected.all(), f'{family}: missing equality contribution'
            np.testing.assert_array_equal(projected, actual['qfrc_constraint'][env, dofs])
            assert np.all(projected * actual['qacc'][env, dofs] > 0)
            for field in ('qpos', 'qvel'):
                assert np.all(actual[field][env, dofs] != np.asarray(frame['entry'][field][env])[dofs])


@pytest.mark.parametrize('family', FAMILIES)
def test_solve_and_commit(measured, family):
    check_response(measured, family)


@pytest.mark.parametrize('family', FAMILIES)
def test_deleted_contribution(measured, family):
    damaged = deepcopy(measured)
    actual = damaged['frames'][1]['actual']
    source = mujoco.MjModel.from_xml_string(sequence.SOURCE).equality(family).id
    for row, owner in enumerate(actual['efc_id'][0]):
        if owner == source:
            actual['efc_force'][0][row] = 0
    with pytest.raises(AssertionError, match='missing equality contribution'):
        check_response(damaged, family)


def test_swapped_coupling_sources(measured):
    damaged = deepcopy(measured)
    ids = damaged['frames'][0]['actual']['efc_id'][0]
    model = mujoco.MjModel.from_xml_string(sequence.SOURCE)
    joint, tendon = (ids.index(model.equality(name).id) for name in ('joint', 'tendon'))
    ids[joint], ids[tendon] = ids[tendon], ids[joint]
    with pytest.raises(AssertionError, match='efc_id'):
        sequence.validate(damaged, damaged['level'])


def test_dropped_solve_force(measured):
    damaged = deepcopy(measured)
    force = damaged['frames'][0]['actual']['efc_force'][0]
    force[:] = [0] * len(force)
    with pytest.raises(AssertionError, match='solve:efc_force'):
        sequence.validate(damaged, damaged['level'])


def test_stale_warmstart(measured):
    damaged = deepcopy(measured)
    first, second = damaged['frames'][:2]
    second['entry']['qacc_warmstart'] = first['entry']['qacc_warmstart']
    with pytest.raises(AssertionError, match='qacc_warmstart'):
        sequence.validate(damaged, damaged['level'])
