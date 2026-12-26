"""Compare physical pendula launches with the compiled kernel's allocation.

Interleave independent trn2 segments.

Independent pulley reroutes on Trainium.
"""

import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from tests.support import fixtures as testing
from tests.support.chip_probe import MODELS, SIZES, empty_launch, resources
from tests.support import segment_chip_measure as chip_measure
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.rigid.tendons.tendon import reference as tendon
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from tests.support.chip_probe import Probe
from tests.chip.actuation.test_transmission import launch, overwrite
from tests.support.segment_chip_measure import kernel_compare, metrics, runner, segments

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('module,rows', [
    ('kinematics', [1]), ('kinematics', [7]), ('kinematics', [128, 1]), ('com_pos', [128, 1]),
])
def test_chip_allocation(monkeypatch, module, rows):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    module = {'kinematics': kinematics, 'com_pos': com_pos}[module]
    segment = module.BINDING.segment
    monkeypatch.setitem(_testing.STAGES, 'com_pos', ('mj_kinematics',))
    model, data = _testing.fixture(segment, 'pendula', sum(rows), 41)
    kernel = module.build(model)
    peak = kernel.sbuf_peak
    recorder = Recorder()
    recorded = []
    record_launch = recorder.record

    def observe(segment, device, seconds, **fields):
        recorded.append((segment, device, fields['kernel'], fields['nenv'], fields['sbuf_allocated']))
        record_launch(segment, device, seconds, **fields)

    monkeypatch.setattr(recorder, 'record', observe)
    monkeypatch.setattr(launcher, '_recorder', recorder)
    for iteration in (1, 2, 1):
        if iteration == 1:
            recorder.reset()
            assert recorder.allocation_report() == Recorder().allocation_report()
            assert recorder.report() == Recorder().report()
        recorded.clear()
        data = launcher.run_segment(model, data, segment, device='trn')
        used = kernel.sbuf_allocated
        assert type(used) is int and used > 0
        assert recorded == [(segment, 'trn', segment, size, used) for size in rows]
        record = launcher.last_run()
        assert record['execution'] == record['executed'] == 'chip'
        assert record['segment'] == segment and record['nenv'] == sum(rows)
        assert record['sbuf_peak'] == peak == kernel.sbuf_peak
        assert 'sbuf_allocated' not in record
        for launch_record, item, size in zip(record['launches'], _device.last_allocations(), rows, strict=True):
            assert launch_record['executed'] == 'chip' and launch_record['kernel'] == segment
            assert launch_record['nenv'] == size and launch_record['sbuf_peak'] == peak
            assert 'sbuf_allocated' not in launch_record
            assert item == dict(kernel=segment, nenv=size, sbuf_allocated=used)
        expected = dict(calls=iteration * len(rows), sbuf_allocated=used)
        assert recorder.allocation_report() == dict(
            segments={segment: dict(**expected, devices={'trn': expected})},
            devices={'trn': expected}, totals=expected)
        legacy = recorder.report()
        assert legacy['totals']['sbuf_peak'] == peak
        assert [event['nenv'] for event in legacy['launches']] == rows * iteration
        assert 'sbuf_allocated' not in str(legacy)


KERNELS = ('com_pos', 'camlight')
STAGES = {'com_pos': ('mj_kinematics',), 'camlight': ('mj_kinematics', 'mj_comPos')}


def run(segment, name, size, baseline=None):
    from nki.compiler import driver

    from neuron_sim.rigid.core.camlight import kernel as camlight
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from tests.support import kernel_contract_checks as _testing

    with patch.dict(_testing.STAGES, STAGES):
        model, data = _testing.fixture(segment, name, size, 41)
    kernel = {'com_pos': com_pos, 'camlight': camlight}[segment].build(model)
    compile_neff = driver._compile_bir_to_neff
    stats = {}

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        state = launcher.run_segment(model, data, segment, device='trn')
    stats['build_sbuf_bytes_per_partition'] = kernel.sbuf_peak
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
    view = _testing.resident_view(model, state)
    first = view.read(*kernel.writes)
    batches = size // 128

    def step():
        result = launcher.run_segment(model, state, segment, device='trn')
        assert result is state
        info = launcher.last_run()
        assert info['uploads'] == 0 and len(info['launches']) == batches
        assert all(event['executed'] == 'chip' for event in info['launches'])
        return [event['seconds'] * 1e6 for event in info['launches']]

    step()
    second = view.read(*kernel.writes)
    expected = launcher.run_segment(model, data, segment, device='reference')
    chip = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['chip']
    assert chip['signed_by']
    for field, value in first.items():
        reference = getattr(expected, field).astype(np.float64)
        assert value.shape == reference.shape and np.isfinite(value).all(), field
        np.testing.assert_array_equal(value.view('u4'), second[field].view('u4'), err_msg=field)
        entry = chip[segment][name][field]
        scaled = np.abs(value - reference) / (np.abs(reference) + entry['floor'])
        assert scaled.max(initial=0) <= entry['float32'], field
    if baseline is not None:
        steps = [step() for _ in range(1000 // batches)]
        times = [duration for row in steps for duration in row]
        launch_us = median(times)
        stats.update(launches=len(times), launches_per_step=batches, median_launch_us=launch_us,
                     fixed_us=baseline, fixed_fraction=baseline / launch_us,
                     us_per_env_step=median(map(sum, steps)) / size)
    return stats


def measure():
    baseline = empty_launch()
    kernels, measurements = {}, {}
    for segment in KERNELS:
        kernels[segment] = {}
        for name in MODELS:
            runs = kernels[segment][name] = {}
            for size in SIZES:
                runs[str(size)] = run(segment, name, size, baseline)
        measurements[segment] = chip_measure.measure(segment, MODELS, 128, 0)
    return dict(target='trn2', G=1, kernels=kernels, measurements=measurements,
                methodology=dict(timing='1000 resident blocking execute calls after two warmup steps, seed 41',
                                 fixed='median of 1000 time <- time launches divided by median launch for fraction',
                                 per_env='median sum of execute times per step divided by nenv',
                                 resources='per launch, post-coloring BIR engine counts and union of non-reserved SB '
                                           'byte intervals per partition; unused engines have zero instructions'))


XML = '''<mujoco><worldbody>
  <body pos=".2 .3 .4">
    <joint type="hinge" axis="{hinge}" pos=".1 -.2 .05"/>
    <inertial pos=".1 .2 -.1" mass="2" diaginertia=".4 .5 .6"/>
    <body pos=".3 -.1 .2">
      <joint type="slide" axis="{slide}"/>
      <inertial pos="-.1 .05 .2" mass="1" diaginertia=".2 .3 .4"/>
    </body>
  </body>
</worldbody></mujoco>'''
AXES = {'A': ('0 0 1', '1 0 0'), 'B': ('0 1 0', '0 0 1')}
FIELDS = ('xaxis', 'xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'xanchor', 'subtree_com', 'cinert', 'cdof')
JOINT_AXIS_CACHE_SIZES = (1, 7, 129)
ORDERS = ('ABA', 'BAB')


def _scorer():
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from tests.support.mujoco_reference.kernel_compare import metrics

    SEGMENTS = (kinematics.BINDING, com_pos.BINDING)
    bounds = metrics.Tolerances.load().for_model('*')
    limits = {name: bounds.lookup(binding.segment, name, 'float32')
              for binding in SEGMENTS for name in binding.writes if name in FIELDS}

    def score(actual, reference):
        return {name: metrics.check_array(name, actual[name], reference[name], *limits[name], np.float32)
                for name in FIELDS}

    return score, limits


def _models():
    scenes = {key: mujoco.MjModel.from_xml_string(XML.format(hinge=hinge, slide=slide))
              for key, (hinge, slide) in AXES.items()}
    first, second = scenes.values()
    for name in ('nq', 'nv', 'nbody', 'njnt', 'body_parentid', 'body_mass', 'body_inertia', 'body_ipos',
                 'body_iquat', 'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr'):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert np.all(np.any(first.jnt_axis != second.jnt_axis, axis=1))
    return scenes


def _reference(scene, qpos, qvel):
    state = mujoco.MjData(scene)
    rows = {name: [] for name in FIELDS}
    for position, velocity_row in zip(qpos, qvel, strict=True):
        state.qpos[:] = position
        state.qvel[:] = velocity_row
        mujoco.mj_kinematics(scene, state)
        mujoco.mj_comPos(scene, state)
        for name in FIELDS:
            rows[name].append(getattr(state, name).copy())
    return {name: np.stack(values) for name, values in rows.items()}


def _resident(scene, qpos, qvel):
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(scene)
    data = loader.make_data(model, len(qpos), np.float32)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    for name in FIELDS:
        getattr(data, name).fill(np.nan)
    return _testing.resident_view(model, data)


def _launch(view, events):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.runtime import conv as _conv

    SEGMENTS = (kinematics.BINDING, com_pos.BINDING)
    data = view._data
    valid = [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    for binding in SEGMENTS:
        assert launcher.run_segment(view._model, data, binding.segment, device='trn') is data
        record = launcher.last_run()
        assert record['executed'] == 'chip' and record['segment'] == binding.segment
        assert [item['nenv'] for item in record['launches']] == valid
        for item in record['launches']:
            assert item['kernel'] == binding.segment and item['executed'] == 'chip'
            assert 0 < item['sbuf_peak'] <= _conv.CAPACITY and item['seconds'] > 0
            events.append(item)
    return view.read(*FIELDS)


def _check(results):
    for result in results.values():
        assert result.ok and result.n > 0, result.line()


def _run(order, nenv):
    score, _ = _scorer()
    scenes = _models()
    lane = np.arange(nenv, dtype=np.float32)
    qpos = np.column_stack((.31 + lane / 512, -.17 - lane / 1024))
    qvel = np.column_stack((.2 + lane / 256, -.4 - lane / 512))
    views = {key: _resident(scene, qpos, qvel) for key, scene in scenes.items()}
    baseline = {}
    frames = []
    for changed in (False, True):
        if changed:
            qpos[-1] = (-.63, .28)
            for view in views.values():
                view.write(env_ids=[nenv - 1], qpos=qpos[-1:])
        references = {key: _reference(scene, qpos, qvel) for key, scene in scenes.items()}
        previous = {}
        for key in order:
            launches = []
            actual = _launch(views[key], launches)
            results = score(actual, references[key])
            _check(results)
            for name, values in actual.items():
                assert results[name].n == references[key][name].size
                if key in previous:
                    assert values.tobytes() == previous[key][name].tobytes(), name
                if changed:
                    assert values[:-1].tobytes() == baseline[key][name][:-1].tobytes(), name
                    if name in ('xaxis', 'xpos', 'xmat', 'cdof'):
                        assert not np.array_equal(values[-1], baseline[key][name][-1]), name
            previous[key] = actual
            frames.append(dict(model=key, changed_lane=nenv - 1 if changed else None, launches=launches,
                               scaled_errors={name: float(result.err) for name, result in results.items()}))
        if not changed:
            baseline = previous
    return dict(order=order, nenv=nenv, frames=frames)


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('nenv', JOINT_AXIS_CACHE_SIZES)
def test_joint_axis_isolation(order, nenv):
    _run(order, nenv)


def _wrong_axes():
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    scenes = _models()
    qpos = np.array([[.31, -.17]], np.float32)
    qvel = np.array([[.2, -.4]], np.float32)
    view = _resident(scenes['B'], qpos, qvel)
    stale = kinematics.build(loader.put_model(scenes['A']))
    launches = []
    with patch.object(kinematics, 'build', return_value=stale) as build:
        actual = _launch(view, launches)
        build.assert_called_once()
    score, _ = _scorer()
    _check(score(actual, _reference(scenes['A'], qpos, qvel)))
    results = score(actual, _reference(scenes['B'], qpos, qvel))
    for name in ('xaxis', 'xpos', 'xquat', 'xmat', 'cdof'):
        result = results[name]
        assert result.n > 0 and result.err > result.tol, result.line()
    with pytest.raises(AssertionError, match='xaxis'):
        _check(results)
    return dict(model='B', injected='A', launches=launches,
                rejected=[result.as_json() for result in results.values() if not result.ok])


def test_wrong_static_axes_rejected():
    _wrong_axes()


def _report(runs, negative):
    _, limits = _scorer()
    kernel_resources = {}
    frames = [run_frame for run_report in runs for run_frame in run_report['frames']]
    for run_frame in [*frames, negative]:
        for item in run_frame['launches']:
            stats = dict(emitted=item.pop('instructions'), sbuf_peak=item.pop('sbuf_peak'))
            assert kernel_resources.setdefault(item['kernel'], stats) == stats
    return dict(target='trn2', G=1, scope='run_segment: kinematics then com_pos; no run_plan',
                axes_hinge_slide=AXES, reference='mj_kinematics + mj_comPos; metrics.check_array */float32',
                floor_and_tolerance=limits, resources=kernel_resources, runs=runs, negative=negative)


PULLEY_BRANCH_POWER_XML = """<mujoco>
  <option gravity="0 0 0" jacobian="sparse"><flag constraint="disable"/></option>
  <worldbody>
    <geom name="left" type="cylinder" size=".5 1"/>
    <geom name="right" type="cylinder" size=".5 1" pos="0 0 3"/>
    <site name="a" pos="-1 .75 0"/><site name="b" pos="-1 .75 3"/>
    <body pos="1 0 0"><joint type="slide" axis="0 1 0"/><geom size=".125" mass="1"/><site name="u"/></body>
    <body pos="1 0 3"><joint type="slide" axis="0 1 0"/><geom size=".125" mass="1"/><site name="v"/></body>
  </worldbody>
  <tendon><spatial name="rope">
    <site site="a"/><geom geom="left"/><site site="u"/><pulley divisor="2"/>
    <site site="b"/><geom geom="right"/><site site="v"/>
  </spatial></tendon>
  <actuator><general tendon="rope" gear="-1.5" gainprm="2" biastype="affine" biasprm="0 0 -.5"/></actuator>
</mujoco>"""
PULLEY_BRANCH_POWER_STAGES = (kinematics, com_pos, tendon, transmission, velocity, actuation)
PULLEY_BRANCH_POWER_FIELDS = tuple(field for stage in PULLEY_BRANCH_POWER_STAGES for field in stage.BINDING.writes
                                   if field != 'act_dot')
ROUTES = ((False, False), (True, False), (True, True), (False, True), (False, False))
PULLEY_BRANCH_POWER_SIZES = (1, 7, 129)
MODES = {'same': 1, 'opposite': -1, 'cancel': -2}
TABLE = metrics.Tolerances.load().for_model('*')
FORWARD = segments.get('forward').writes
EPS = 16 * np.finfo(np.float32).eps


def models():
    source = runner.mjref.round_model_f32(mujoco.MjModel.from_xml_string(PULLEY_BRANCH_POWER_XML))
    assert not source.tendon_armature.any()
    return source, loader.put_model(source)


@pytest.fixture(scope='module')
def pair():
    return models()


def frame(source, model, size, mode, route):
    data = loader.make_data(model, size, np.float32)
    rows = np.arange(size)
    data.qpos[:] = np.where(route, -.25, .5)
    data.qvel[:] = (.25 + rows[:, None] / 1024) * np.array([1, MODES[mode]])
    data.ctrl[:, 0] = np.where(rows % 2, -.5, .625) + rows / 2048
    states = []
    for row in range(size):
        state = mujoco.MjData(source)
        for field in ('qpos', 'qvel', 'ctrl'):
            getattr(state, field)[:] = getattr(data, field)[row]
        mujoco.mj_forward(source, state)
        assert not state.warning.number.any() and state.nefc == 0
        states.append(state)
    return data, states, loader.put_data(source, states, model, np.float64)


def check(segment, field, got, expected, level):
    key = 'forward' if level != 'chip' and field in FORWARD else segment
    floor, tol = TABLE.lookup(key, field, level)
    return metrics.check_array(field, got, expected, floor, tol, 'float32' if level == 'chip' else level)


def compare(source, model, data, states, expected, actual):
    local = data
    double = loader.make_data(model, data.nenv, np.float64).replace(
        **{name: getattr(data, name).astype(np.float64) for name in ('qpos', 'qvel', 'ctrl')})
    errors = {}
    for stage in PULLEY_BRANCH_POWER_STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model.cast(np.float32), local)
        double = stage.run(model, double)
        got = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        numpy_ref = {name: getattr(replay, name) for name in got}
        full = {name: getattr(double, name) for name in got}
        if stage is tendon:
            spec = segments.get(segment)
            snapshots = [runner.snapshot(spec, source, state, {}) for state in states]
            case = runner.Case(spec, segment, '*', 'inline', None, data.nenv, 1941, 0, 1,
                               source, source, states, snapshots, {})
            groups = (runner.compare(case, got, TABLE, 'float32', np.float32),
                      kernel_compare.kernel_vs_reference(case, got, numpy_ref, TABLE, 'chip'),
                      runner.compare(case, full, TABLE, 'float64', np.float64))
        else:
            reference = {name: getattr(expected, name) for name in got}
            groups = ([check(segment, name, got[name], reference[name], 'float32') for name in got],
                      [check(segment, name, got[name], numpy_ref[name], 'chip') for name in got],
                      [check(segment, name, full[name], reference[name], 'float64') for name in got])
        for label, results in zip(('chain', 'replay', 'double'), groups, strict=True):
            assert len(results) == len(got)
            for result in results:
                assert result.ok, result.line()
                if result.tol:
                    errors[f'{label}/{result.field}'] = float(result.err / result.tol)
        local = local.replace(**got)
    return errors


def ratio(value, terms):
    limit = EPS * (1 + np.abs(terms).sum(axis=-1))
    return float(np.max(abs(value - terms.sum(axis=-1)) / limit))


def balance(source, data, actual, route, mode):
    objects = actual['wrap_obj'].reshape(data.nenv, -1)
    points = actual['wrap_xpos'].reshape(data.nenv, -1, 3).astype(np.float64)
    ids = []
    slopes = []
    for branch, name in enumerate(('left', 'right')):
        if branch:
            ids.append(-2)
        ids.append(-1)
        if route[branch]:
            ids.extend([source.geom(name).id] * 2)
        ids.append(-1)
        edge = points[:, len(ids) - 1] - points[:, len(ids) - 2]
        slopes.append(edge[:, 1] / np.linalg.norm(edge, axis=1))
    np.testing.assert_array_equal(actual['ten_wrapadr'], 0)
    np.testing.assert_array_equal(actual['ten_wrapnum'], len(ids))
    np.testing.assert_array_equal(objects[:, :len(ids)], np.broadcast_to(ids, (data.nenv, len(ids))))
    divisor, = source.wrap_prm[source.wrap_type == mujoco.mjtWrap.mjWRAP_PULLEY]
    rates = np.stack(slopes, axis=1) * data.qvel / [1, divisor]
    assert np.all(rates[:, 0] * rates[:, 1] * MODES[mode] > 0)
    if mode == 'cancel' and route[0] == route[1]:
        assert np.all(abs(rates.sum(axis=1)) <= EPS * (1 + abs(rates).sum(axis=1)))
    force = actual['actuator_force'].astype(np.float64)
    moment = actual['actuator_moment'].astype(np.float64)
    motor = actual['actuator_velocity'].astype(np.float64)
    joint = actual['qfrc_actuator'].astype(np.float64)
    power = (force * motor).sum(axis=1)
    errors = dict(speed=ratio(actual['ten_velocity'][:, 0], rates),
                  motor=ratio(motor[:, 0], source.actuator_gear[0, 0] * rates),
                  projection=ratio(joint, moment.transpose(0, 2, 1) * force[:, None]),
                  power=ratio(power, joint * data.qvel))
    assert max(errors.values()) <= 1, errors
    return errors, dict(path=ids, rates=rates[-1].tolist(), ten_velocity=float(actual['ten_velocity'][-1, 0]),
                        force=float(force[-1, 0]), drive_W=float(power[-1]), joint_W=float(joint[-1] @ data.qvel[-1]))


def reject(model, view, expected, actual, previous, changed, divisor):
    faults = {}
    for fault in ('stale', 'unweighted'):
        if fault == 'unweighted':
            field = 'ten_J'
            wrong = actual[field].copy()
            wrong[:, 0, 1] *= divisor
            stages = (transmission, velocity, actuation)
            targets = ('ten_velocity', 'actuator_velocity', 'qfrc_actuator')
        else:
            field = 'actuator_moment'
            wrong = actual[field].copy()
            wrong[:, 0, changed] = previous[:, 0, changed]
            stages = (actuation,)
            targets = ('qfrc_actuator',)
        overwrite(view, field, wrong)
        records = launch(model, view, stages)
        outputs = view.read(*targets)
        rejected = {}
        for name in targets:
            segment = 'actuation' if name == 'qfrc_actuator' else 'velocity'
            result = check(segment, name, outputs[name], getattr(expected, name), 'float32')
            assert not result.ok and np.isfinite(result.err) and result.err > result.tol, result.line()
            rejected[name] = float(result.err / result.tol)
        faults[fault] = dict(rejected=rejected, launches=records)
        overwrite(view, field, actual[field])
    return faults


def pulley_branch_power_run(pair, size, mode):
    from tests.support import kernel_contract_checks as _testing

    source, full_model = pair
    model = full_model.cast(np.float32)
    report = dict(size=size, mode=mode, frames=[], maxima={})
    previous = None
    for index, route in enumerate(ROUTES):
        data, states, expected = frame(source, model, size, mode, route)
        if previous is None:
            view = _testing.resident_view(model, data)
        else:
            overwrite(view, 'qpos', data.qpos)
        records = launch(model, view, PULLEY_BRANCH_POWER_STAGES)
        actual = view.read(*PULLEY_BRANCH_POWER_FIELDS)
        errors = compare(source, full_model, data, states, expected, actual)
        residuals, sample = balance(source, data, actual, route, mode)
        errors.update(residuals)
        for key, value in errors.items():
            report['maxima'][key] = max(value, report['maxima'].get(key, 0))
        moment = actual['actuator_moment']
        if previous is not None:
            changed, = np.flatnonzero(np.not_equal(route, ROUTES[index - 1]))
            assert np.all(previous[:, 0, changed] != moment[:, 0, changed])
            np.testing.assert_array_equal(previous[:, 0, 1 - changed], moment[:, 0, 1 - changed])
            if mode == 'cancel' and index in (1, 2):
                divisor, = source.wrap_prm[source.wrap_type == mujoco.mjtWrap.mjWRAP_PULLEY]
                sample['faults'] = reject(model, view, expected, actual, previous, changed, divisor)
        report['frames'].append(dict(launches=records, last=sample))
        previous = moment
    return report


@pytest.mark.parametrize('size', PULLEY_BRANCH_POWER_SIZES)
@pytest.mark.parametrize('mode', MODES)
def test_branch_power(pair, size, mode):
    pulley_branch_power_run(pair, size, mode)


def pulley_branch_power_measure():
    setup = models()
    reports = [pulley_branch_power_run(setup, size, mode) for mode in MODES for size in PULLEY_BRANCH_POWER_SIZES]
    kernel_resources = {}
    for stage in PULLEY_BRANCH_POWER_STAGES:
        segment = stage.BINDING.segment
        kernel = ops.locate(segment, 'kernel').build(setup[1].cast(np.float32))
        kernel_resources[segment] = Probe(kernel).stats
    maxima = {}
    for report in reports:
        for key, value in report.pop('maxima').items():
            maxima[key] = max(value, maxima.get(key, 0))
        timings = {}
        for frame_record in report['frames']:
            groups = [('chain', frame_record)] + list(frame_record['last'].get('faults', {}).items())
            for group, record in groups:
                for event in record.pop('launches'):
                    name = event['module'].split('.')[0]
                    samples = timings.setdefault(f'{group}/{name}', [])
                    assert len(event['seconds']) == event['execute'] and min(event['seconds']) > 0
                    samples.extend(event['seconds'])
        report['launches'] = {key: dict(count=len(values), median_us=1e6 * float(np.median(values)))
                              for key, values in timings.items()}
    return dict(target='trn2', resources=kernel_resources, max_error_over_bound=maxima, runs=reports)
