"""Two live RK4 trial positions consumed directly from Trainium HBM.

Live half-step velocity and activation buffers across separate trn2 launches.

Last device reader of a half-step velocity before full-step slot reuse.

Resident CG and RK4 leaves with prescribed unit-mass equality problems.

Persistent world loads at the three trial configurations of a trn2 RK4 chain.

Interleave resident RK4 snapshots, with a separate clock reference.

Trainium leaf launches for the RK4 activation subchain, not a full step.

Resident step-start tensors, three trial leaves and one finish leaf.
"""

import json
from collections import Counter
from copy import copy
from dataclasses import replace
from functools import cache
from itertools import combinations

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.types import DisableBit
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from neuron_sim.rigid.integrators.integrate_rk4.static import advance_tables
from tests.support import fixtures as testing
from tests.support import segment_chip_measure as chip_measure
from tests.support.segment_chip_measure import metrics, runner, segments
from tests.rigid.integrators import test_rk4_actuation_chain as reference

pytestmark = pytest.mark.chip

TOL = chip_measure.metrics.Tolerances.load().for_model('*')
SIZES = (1, 7, 129)
ORDERS = ('AB', 'BA', 'ABAB')
FAULTS = ('swap', 'reuse')

XML = """
<mujoco>
  <option integrator="RK4" timestep="0.125"/>
  <worldbody>
    <body><joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".05"/>
      <body pos="0 0 .3"><joint type="hinge" axis="0 0 1"/>
        <geom type="sphere" size=".04" pos=".25 0 0"/>
        <site pos=".5 .125 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@cache
def _position_versions_kernels():
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    source = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(source).cast(np.float32)
    stage = _rk4_smooth_stage._state_kernel(model, 1, source.opt.timestep / 2)
    consumer = kinematics.build(model)
    assert consumer.input_names == ('qpos',)
    return source, model, stage, consumer


def _reference(source, initial, rate, outputs):
    data = mujoco.MjData(source)
    positions = initial.astype(np.float64)
    frames = {name: [] for name in outputs}
    for position, tangent in zip(positions, rate.astype(np.float64), strict=True):
        mujoco.mj_integratePos(source, position, tangent, source.opt.timestep / 2)
        data.qpos[:] = position
        mujoco.mj_fwdPosition(source, data)
        for name in frames:
            frames[name].append(getattr(data, name).copy())
    return positions, {name: np.stack(rows) for name, rows in frames.items()}


def _check(segment, actual, expected):
    testing.assert_fields(actual, expected, segment, dtype=np.float32)
    worst = 0.
    for name, reference_field in expected.items():
        floor, bound = TOL.lookup(segment, name, 'chip')
        target = reference_field.astype(np.float32).astype(np.float64)
        scaled = float(np.max(abs(actual[name] - target) / (abs(target) + floor)))
        assert scaled <= bound, f'{name}: {scaled} > {bound}'
        worst = max(worst, scaled / bound)
    return worst


class Transfers(Counter):
    def transfer(self, direction, size):
        assert direction == 'out'
        self['downloads'] += 1
        self['bytes_out'] += size


def _run(nenv, order, fault=None):
    from neuron_sim.runtime import device as _device
    source, model, stage, consumer = _position_versions_kernels()
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 256
    initial = lane + np.array([-.25, .125], np.float32)
    rates = {'A': lane + np.array([2, -1], np.float32), 'B': -lane + np.array([-3, 2], np.float32)}
    expected = {key: _reference(source, initial, rate, consumer.writes) for key, rate in rates.items()}
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    ids = np.arange(nenv)
    transfers = Transfers()
    events = []
    errors = Counter()

    def upload(name, values):
        padded = np.concatenate((values, np.broadcast_to(values[0], (-nenv % 128, values.shape[1]))))
        return [_device._upload_batch(batch, name, transfers) for batch in padded.reshape(-1, 128, values.shape[1])]

    def read(data, name):
        return _device.read(data, name, ids, transfers)

    def record(label, kernel, launches):
        assert [item['nenv'] for item in launches] == batches
        assert all(item['executed'] == 'chip' and item['kernel'] == kernel for item in launches)
        events.append(dict(version=label, kernel=kernel, rows=batches,
                           seconds=[item['seconds'] for item in launches]))

    inputs = dict(qpos=initial, qvel=rates['A'], time=1 + lane, previous_qacc=lane + rates['B'])
    fields = {name: (value.shape[1:], value.dtype) for name, value in inputs.items()}
    fields['position_rate'] = fields['qvel']
    base = _device.DeviceData(nenv, initial.dtype, fields, {key: upload(key, val) for key, val in inputs.items()}, {})
    rate_slots = {key: upload('position_rate', rate) for key, rate in rates.items()}
    trials = {}
    snapshots = {}

    def produce(key, reuse=None):
        tensors = {name: parts.copy() for name, parts in base.tensors.items()}
        tensors['position_rate'] = rate_slots[key]
        spare = {} if reuse is None else {('qpos', idx): slot for idx, slot in enumerate(reuse)}
        trial = _device.DeviceData(nenv, initial.dtype, fields, tensors, spare)
        launches = []
        _device._launch(model, trial, stage, launches, transfers)
        record(key, stage.segment, launches)
        assert trial.written == set(stage.writes)
        assert read(base, 'qpos').tobytes() == initial.tobytes()
        position = read(trial, 'qpos')
        error = _check('integrate_rk4', {'qpos': position}, {'qpos': expected[key][0]})
        errors['qpos'] = max(errors['qpos'], error)
        snapshots[key] = position.tobytes()
        return trial

    for key in 'AB':
        trials[key] = produce(key)
    slots = [slot for state in (base, *trials.values()) for slot in state.tensors['qpos']]
    assert len({id(slot) for slot in slots}) == 3 * len(batches)
    assert read(trials['A'], 'qpos').tobytes() == snapshots['A']
    template = loader.make_data(model, nenv, np.float32)
    frames = {name: (getattr(template, name).shape[1:], initial.dtype) for name in consumer.writes}
    outputs = {name: [None] * len(batches) for name in frames}
    observed = {}
    rejections = []
    for index, key in enumerate(order):
        if fault == 'reuse' and index == 2:
            overwritten = produce('B', trials['A'].tensors['qpos'])
            assert all(left is right for left, right in zip(overwritten.tensors['qpos'],
                                                            trials['A'].tensors['qpos'], strict=True))
        selected = {'A': 'B', 'B': 'A'}[key] if fault == 'swap' else key
        outputs['qpos'] = trials[selected].tensors['qpos']
        data = _device.DeviceData(nenv, initial.dtype, fields | frames, outputs, {})
        assert launcher.run_segment(model, data, 'kinematics', device='trn') is data
        info = launcher.last_run()
        assert info['execution'] == 'chip' and info['uploads'] == info['bytes_in'] == 0
        record(selected, consumer.segment, info['launches'])
        assert data.written == set(frames)
        actual = {name: read(data, name).reshape(expected[key][1][name].shape) for name in frames}
        assert read(base, 'qpos').tobytes() == initial.tobytes()
        if fault == 'swap' or (fault == 'reuse' and index == 2):
            with pytest.raises(AssertionError, match='^xpos: .* > ') as caught:
                _check('kinematics', actual, expected[key][1])
            rejections.append(str(caught.value).splitlines()[0])
            _check('kinematics', actual, expected['B' if key == 'A' else 'A'][1])
            continue
        error = _check('kinematics', actual, expected[key][1])
        errors['kinematics'] = max(errors['kinematics'], error)
        for label, trial in trials.items():
            assert read(trial, 'qpos').tobytes() == snapshots[label]
        if key in observed:
            for name in frames:
                np.testing.assert_array_equal(actual[name], observed[key][name])
        observed[key] = actual
    assert len(rejections) == {'swap': 2, 'reuse': 1, None: 0}[fault]
    if not fault:
        for name in ('xpos', 'site_xpos', 'xmat'):
            difference = observed['A'][name] != observed['B'][name]
            assert difference.reshape(nenv, -1).any(axis=1).all(), name
    assert transfers['uploads'] == 6 * len(batches)
    return dict(nenv=nenv, order=order, fault=fault, rejections=rejections, events=events,
                transfers=transfers, max_chip_ratio=errors)


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('order', ORDERS)
def test_position_versions(nenv, order):
    _run(nenv, order)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_wrong_position(fault):
    _run(129, 'AB' if fault == 'swap' else 'ABA', fault)


RK4_STAGE_VERSIONS_TOL = chip_measure.metrics.Tolerances.load().for_model('*')
GROUPS = ('velocity', 'activation', 'both')
RK4_STAGE_VERSIONS_SIZES = (1, 7, 129)
RK4_STAGE_VERSIONS_XML = """
<mujoco>
  <option integrator="RK4" timestep=".125"/>
  <worldbody>
    <body>
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <geom type="sphere" size=".05"/>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="x" kv="2"/>
    <general joint="y" dyntype="filter" dynprm=".25" gainprm="3"
             biastype="affine" biasprm="0 0 -1"/>
  </actuator>
</mujoco>
"""


@cache
def _setup():
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.actuation.core.actuation import kernel as actuation
    source = mujoco.MjModel.from_xml_string(RK4_STAGE_VERSIONS_XML)
    model = loader.put_model(source).cast(np.float32)
    stage = _rk4_smooth_stage._state_kernel(model, 1, source.opt.timestep / 2)
    return source, model, stage, actuation.build(model)


def _drive_reference(source, state, ctrl, outputs):
    data = mujoco.MjData(source)
    result = {name: [] for name in outputs}
    for index, control in enumerate(ctrl):
        data.qpos[:] = state['qpos'][index]
        data.qvel[:] = state['qvel'][index]
        data.act[:] = state['act'][index]
        data.ctrl[:] = control
        mujoco.mj_fwdPosition(source, data)
        mujoco.mj_fwdVelocity(source, data)
        np.testing.assert_array_equal(data.actuator_velocity, data.qvel)
        np.testing.assert_array_equal(data.actuator_length, data.qpos)
        mujoco.mj_fwdActuation(source, data)
        for name in outputs:
            result[name].append(getattr(data, name).copy())
    return {name: np.stack(rows) for name, rows in result.items()}


def _rk4_stage_versions_check(segment, actual, expected):
    assert actual.keys() == expected.keys()
    ratios = {}
    for name, reference_field in expected.items():
        floor, limit = RK4_STAGE_VERSIONS_TOL.lookup(segment, name, 'chip')
        target = reference_field.astype(np.float32).astype(np.float64)
        error = float(np.max(abs(actual[name] - target) / (abs(target) + floor)))
        assert error <= limit, f'{name}: {error} > {limit}'
        ratios[name] = error / limit
    testing.assert_fields(actual, expected, segment, dtype=np.float32)
    return ratios


class rk4_stage_versions_Transfers(Counter):
    def transfer(self, direction, size):
        assert direction == 'out'
        self['downloads'] += 1
        self['bytes_out'] += size


def _rk4_stage_versions_run(nenv, group, swap=False):
    from neuron_sim.runtime import device as _device
    source, model, stage, drive = _setup()
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 256
    initial = dict(qpos=lane + np.array([-.25, .5], np.float32), qvel=lane + np.array([.125, -.25], np.float32),
                   act=.25 - lane, time=1 + lane)
    common = dict(ctrl=lane + np.array([.25, .375], np.float32), qfrc_gravcomp=np.zeros_like(initial['qvel']),
                  actuator_moment=np.broadcast_to(np.eye(2, dtype=np.float32), (nenv, 2, 2)))
    rates = dict(position_rate=initial['qvel'], previous_qacc=lane + np.array([2, -1], np.float32),
                 previous_act_dot=2 + lane)
    other = rates.copy()
    if group != 'activation':
        other['previous_qacc'] = -rates['previous_qacc']
    if group != 'velocity':
        other['previous_act_dot'] = -rates['previous_act_dot']
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    ids = np.arange(nenv)
    transfers = rk4_stage_versions_Transfers()
    events = []
    fields = {name: (array.shape[1:], array.dtype) for name, array in (initial | common | rates).items()}
    fields.update(actuator_velocity=fields['qvel'], actuator_length=fields['qpos'], act_dot=fields['act'],
                  actuator_force=fields['qvel'], qfrc_actuator=fields['qvel'])

    def upload(values):
        padded = np.pad(ids, (0, -nenv % 128)).reshape(-1, 128)
        return {name: [_device._upload_batch(array[rows], name, transfers) for rows in padded]
                for name, array in values.items()}

    def resident(slots):
        return _device.DeviceData(nenv, lane.dtype, fields, slots, {})

    def read(data, names):
        return {name: _device.read(data, name, ids, transfers) for name in names}

    base = resident(upload(initial))
    fixed = upload(common)
    derivatives = {'A': upload(rates), 'B': upload(other)}
    uploads = transfers['uploads']

    def launch(kernel, data, version):
        launches = []
        _device._launch(model, data, kernel, launches, transfers)
        assert transfers['uploads'] == uploads
        assert data.written == set(kernel.writes)
        assert [item['nenv'] for item in launches] == batches
        assert all(item['executed'] == 'chip' and item['kernel'] == kernel.segment for item in launches)
        for name, value in read(base, initial).items():
            assert value.tobytes() == initial[name].tobytes(), name
        events.append(dict(kernel=kernel.segment, version=version, executed=launches[0]['executed'],
                           rows=batches, seconds=[item['seconds'] for item in launches]))
        return read(data, kernel.writes)

    trials, snapshots, references = {}, {}, {}
    half = source.opt.timestep / 2
    for key, derivative in (('A', rates), ('B', other)):
        trial = resident({name: slots.copy() for name, slots in base.tensors.items()} | derivatives[key])
        trials[key] = trial
        state = snapshots[key] = launch(stage, trial, key)
        expected = {name: initial[name].astype(np.float64) + half * np.asarray(rate, np.float64)
                    for name, rate in dict(qpos=derivative['position_rate'], qvel=derivative['previous_qacc'],
                                           act=derivative['previous_act_dot'], time=1).items()}
        events[-1]['chip_ratio'] = _rk4_stage_versions_check('integrate_rk4', state, expected)
        references[key] = _drive_reference(source, state, common['ctrl'], drive.writes)

    for name in initial:
        slots = [slot for data in (base, *trials.values()) for slot in data.tensors[name]]
        assert len(set(map(id, slots))) == 3 * len(batches)
        changed = (name == 'qvel' and group != 'activation') or (name == 'act' and group != 'velocity')
        assert np.all((snapshots['A'][name] != snapshots['B'][name]) == changed), name

    seen = {}
    for requested in 'ABA':
        selected = {'A': 'B', 'B': 'A'}[requested] if swap else requested
        tensors = trials[selected].tensors
        outputs = {name: [None] * len(batches) for name in drive.writes}
        consumer = resident(fixed | outputs | dict(actuator_velocity=tensors['qvel'], act=tensors['act'],
                                                    actuator_length=tensors['qpos']))
        actual = launch(drive, consumer, selected)
        events[-1]['requested'] = requested
        expected_key = selected if swap else requested
        events[-1]['chip_ratio'] = _rk4_stage_versions_check('actuation', actual, references[expected_key])
        if swap:
            with pytest.raises(AssertionError, match=r'^(act_dot|actuator_force|qfrc_actuator): .* > ') as caught:
                _rk4_stage_versions_check('actuation', actual, references[requested])
            events[-1]['rejected'] = str(caught.value).splitlines()[0]
        for key, trial in trials.items():
            for name, value in read(trial, initial).items():
                assert value.tobytes() == snapshots[key][name].tobytes(), name
        if selected in seen:
            for name in actual:
                np.testing.assert_array_equal(actual[name], seen[selected][name])
        seen[selected] = actual
    for name, mask in {'act_dot': [group != 'velocity'], 'actuator_force': [group != 'activation', True],
                       'qfrc_actuator': [group != 'activation', True]}.items():
        assert np.all((seen['A'][name] != seen['B'][name]) == mask), name
    differences = {name: float(np.max(abs(snapshots['A'][name] - snapshots['B'][name]))) for name in initial}
    return dict(nenv=nenv, group=group, swap=swap, events=events, transfers=transfers,
                max_stage_delta=differences, initial_bitwise_checks=len(events),
                uploads_after_setup=transfers['uploads'] - uploads)


@pytest.mark.parametrize('group', GROUPS)
@pytest.mark.parametrize('nenv', RK4_STAGE_VERSIONS_SIZES)
def test_stage_versions(nenv, group):
    _rk4_stage_versions_run(nenv, group)


@pytest.mark.parametrize('group', GROUPS)
def test_reject_swapped_versions(group):
    _rk4_stage_versions_run(129, group, swap=True)


STEP = .125
LAST_READER_SIZES = (1, 7, 129)
LAST_READER_XML = f'''<mujoco><option integrator="RK4" timestep="{STEP}"/>
<worldbody><body><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
<geom size=".1"/></body></worldbody></mujoco>'''


def _pack(name, widths, groups):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    context = _conv.Context(1)
    inputs = {port: context.temp(rows, 2) for port, rows in widths.items()}
    outputs = {}
    for output, ports in groups.items():
        target = context.temp(sum(widths[port] for port in ports), 2)
        offset = 0
        for port in ports:
            context.issue('copy', target.rows(offset, widths[port]), inputs[port])
            offset += widths[port]
        outputs[output] = target
    return _rk4_plan._leaf(name, context, inputs.items(), outputs.items())


@cache
def _build():
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    model = loader.put_model(mujoco.MjModel.from_xml_string(LAST_READER_XML)).cast(np.float32)
    half, full = (_rk4_smooth_stage._state_kernel(model, 1, step) for step in (STEP / 2, STEP))
    prefix = _pack('prefix', dict(start=1, first=1, second=1), dict(prefix=('start', 'first', 'second')))
    accelerations = dict.fromkeys(('acc0', 'acc1', 'acc2', 'acc3'), 1)
    history = _pack('history', dict(prefix=3, last=1, **accelerations),
                    dict(position_rate=('prefix', 'last'), previous_qacc=tuple(accelerations)))
    return model, dict(half=half, full=replace(full, segment='rk4_stage_state_full'), prefix=prefix,
                       history=history, finish=_rk4_plan._finish(model, 1))


def _inputs(nenv):
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 256
    values = dict(qpos=lane + np.array([-.25, .5], np.float32), qvel=lane + np.array([1, -2], np.float32),
                  time=1 + lane)
    for index, pair in enumerate(((3, -4), (-7, 6), (9, -8), (-2, 5))):
        values[f'acc{index}'] = np.array(pair, np.float32) + (index + 1) * lane
    return values


def _last_reader_reference(values):
    start = {key: value.astype(np.float64) for key, value in values.items()}
    acc = np.stack([start[f'acc{index}'] for index in range(4)], axis=1)
    rates = [start['qvel']]
    expected = {}
    for index, (label, step) in enumerate(zip('ABC', (STEP / 2, STEP / 2, STEP), strict=True)):
        velocity = start['qvel'] + step * acc[:, index]
        expected[label] = dict(qpos=start['qpos'] + step * rates[-1], qvel=velocity, time=start['time'] + step)
        rates.append(velocity)
    rates = np.stack(rates, axis=1)
    weights = np.array([1, 2, 2, 1]) * STEP / 6
    expected['finish'] = dict(qpos=start['qpos'] + weights @ rates, qvel=start['qvel'] + weights @ acc,
                              time=start['time'] + STEP)
    return expected, rates, acc


def _last_reader_run(nenv, mode):
    from neuron_sim.runtime import device as _device
    model, leaves = _build()
    values = _inputs(nenv)
    expected, rates, acc = _last_reader_reference(values)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    transfers = Transfers()
    buffers, slots, owners, observed = {}, {}, {}, {}
    events = []
    for name, value in values.items():
        padded = np.concatenate((value, np.repeat(value[:1], -nenv % 128, axis=0)))
        buffers[name] = [_device._upload_batch(batch, name, transfers) for batch in np.split(padded, len(batches))]
        slots[name] = owners[name] = name
    uploads = transfers['uploads']

    def launch(label, kind, sources, shapes, reuse=None):
        leaf = leaves[kind]
        assert set(sources) == set(leaf.reads) and set(shapes) == set(leaf.writes)
        stale = {port: owners[slots[key]] for port, key in sources.items() if owners[slots[key]] != key}
        assert stale == ({'first': 'C.qvel'} if mode == 'early' and label == 'prefix' else {})
        tensors = {port: buffers[key].copy() for port, key in sources.items()}
        spare = {}
        if reuse:
            spare = {('qvel', index): tensor for index, tensor in enumerate(buffers[reuse])}
        for port in shapes:
            tensors.setdefault(port, [None] * len(batches))
        fields = {port: (shape, np.dtype(np.float32)) for port, shape in shapes.items()}
        data = _device.DeviceData(nenv, np.dtype(np.float32), fields, tensors, spare)
        launches = []
        _device._launch(model, data, leaf, launches, transfers)
        assert data.written == set(shapes) and transfers['uploads'] == uploads
        assert [item['nenv'] for item in launches] == batches
        assert all(item['executed'] == 'chip' and item['kernel'] == leaf.segment and item['seconds'] > 0
                   for item in launches)
        outputs = {}
        actual = {}
        for port in shapes:
            key = f'{label}.{port}'
            buffers[key] = tensors[port]
            slots[key] = reuse if reuse and port == 'qvel' else key
            outputs[key] = slots[key]
            owners[slots[key]] = key
            if slots[key] != key:
                assert all(new is old for new, old in zip(buffers[key], buffers[reuse], strict=True))
            actual[port] = _device.read(data, port, np.arange(nenv), transfers)
            observed[key] = actual[port]
        event = dict(label=label, kernel=leaf.segment, inputs=sources, overwritten_inputs=stale, output_slots=outputs,
                     seconds=[item['seconds'] for item in launches],
                     batch_first_rows={port: value[::128].tolist() for port, value in actual.items()})
        events.append(event)
        if label in expected:
            event['max_chip_ratio'] = _check('integrate_rk4', actual, expected[label])
        return actual

    base = dict(qpos='qpos', qvel='qvel', time='time')
    state = {key: values[key].shape[1:] for key in base}

    def stage(label, rate, acceleration):
        reuse = 'A.qvel' if label == 'C' and mode != 'independent' else None
        launch(label, 'full' if label == 'C' else 'half', dict(base, position_rate=rate, previous_qacc=acceleration),
               state, reuse)

    stage('A', 'qvel', 'acc0')
    stage('B', 'A.qvel', 'acc1')
    if mode == 'early':
        stage('C', 'B.qvel', 'acc2')
    prefix = launch('prefix', 'prefix', dict(start='qvel', first='A.qvel', second='B.qvel'),
                    dict(prefix=(3, 2)))['prefix']
    if mode != 'early':
        np.testing.assert_array_equal(prefix, rates[:, :3])
        stage('C', 'B.qvel', 'acc2')
    else:
        np.testing.assert_array_equal(prefix, rates[:, [0, 3, 2]])
    ports = dict(prefix='prefix.prefix', last='C.qvel', acc0='acc0', acc1='acc1', acc2='acc2', acc3='acc3')
    history = launch('history', 'history', ports, dict(position_rate=(4, 2), previous_qacc=(4, 2)))
    np.testing.assert_array_equal(history['previous_qacc'], acc)
    np.testing.assert_array_equal(history['position_rate'], rates[:, [0, 3, 2, 3]] if mode == 'early' else rates)
    finish = dict(base, position_rate='history.position_rate', previous_qacc='history.previous_qacc')
    if mode == 'early':
        with pytest.raises(AssertionError, match='^qpos: .* > ') as caught:
            launch('finish', 'finish', finish, state)
        events[-1]['rejection'] = str(caught.value).splitlines()[0]
        corrupted = expected['finish'].copy()
        corrupted['qpos'] = corrupted['qpos'] + STEP / 3 * (rates[:, 3] - rates[:, 1])
        _check('integrate_rk4', {port: observed[f'finish.{port}'] for port in state}, corrupted)
    else:
        launch('finish', 'finish', finish, state)
    refs = {id(tensor.tensor_ref) for parts in buffers.values() for tensor in parts}
    assert len(refs) == len(set(slots.values())) * len(batches)
    last = {source: event['label'] for event in events for source in event['inputs'].values()}
    assert last['A.qvel'] == 'prefix' and last['B.qvel'] == ('prefix' if mode == 'early' else 'C')
    return observed, dict(nenv=nenv, mode=mode, rows=batches, events=events, last_reader=last,
                          physical_slots=len(refs), transfers=transfers)


def _compare(nenv):
    independent, baseline = _last_reader_run(nenv, 'independent')
    reused, compact = _last_reader_run(nenv, 'reuse')
    assert baseline['physical_slots'] - compact['physical_slots'] == len(compact['rows'])
    assert independent.keys() == reused.keys()
    for key, actual in reused.items():
        np.testing.assert_array_equal(actual, independent[key], err_msg=key)
    return baseline, compact


@pytest.mark.parametrize('nenv', LAST_READER_SIZES)
def test_last_reader(nenv):
    _compare(nenv)


@pytest.mark.parametrize('nenv', LAST_READER_SIZES)
def test_early_overwrite(nenv):
    _last_reader_run(nenv, 'early')


RK4_WARMSTART_VERSIONS_TOL = metrics.Tolerances.load().for_model('*')
RK4_WARMSTART_VERSIONS_STEP = .125
HISTORY = 'qacc_warmstart'
INT = {'entry_active', 'solver_niter', 'rounds', 'committed', 'next_active'}
RK4_WARMSTART_VERSIONS_XML = f'''<mujoco><option solver="CG" integrator="RK4" timestep="{RK4_WARMSTART_VERSIONS_STEP}" iterations="1"
    ls_iterations="4" tolerance="0"/><worldbody><body><joint name="x" type="slide" axis="1 0 0"/>
    <geom mass="1" size=".1"/></body></worldbody><equality><joint joint1="x" solimp=".5 .5 .01"/>
    </equality><actuator><general joint="x" dyntype="filter" dynprm="1"/></actuator></mujoco>'''


def _rk4_warmstart_versions_pack():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    context = _conv.Context(1)
    ports = {f'row{index}': context.temp(1, 1) for index in range(4)}
    rows = context.temp(4, 1)
    for index, tile in enumerate(ports.values()):
        context.issue('copy', rows.rows(index, 1), tile)
    return _rk4_plan._leaf('rk4_pack_rows', context, ports.items(), [('rows', rows)])


@cache
def _rk4_warmstart_versions_build(disabled):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    source = mujoco.MjModel.from_xml_string(RK4_WARMSTART_VERSIONS_XML)
    if disabled:
        source.opt.disableflags |= int(DisableBit.WARMSTART)
    model = loader.put_model(source).cast(np.float32)
    start, iteration = solve_cg._plan_and_leaves(model, 1)[1]
    half = _rk4_smooth_stage._state_kernel(model, 1, RK4_WARMSTART_VERSIONS_STEP / 2)
    full = replace(_rk4_smooth_stage._state_kernel(model, 1, RK4_WARMSTART_VERSIONS_STEP), segment='rk4_stage_state_full')
    scalar, projection = integrate_rk4.advance_tables(model)
    return model, start, iteration, (half, half, full), _rk4_warmstart_versions_pack(), _rk4_plan._finish(scalar, 1), integrate_rk4._commit(
        model, 1, projection)


def _read(tensors):
    return np.concatenate([tensor.numpy().reshape(128, -1) for tensor in tensors])


def _bound(name, error, scale, ratios):
    ratio = float(np.max(abs(error) / (16 * np.finfo(np.float32).eps * (1 + scale))))
    assert ratio <= 1, (name, ratio)
    ratios[name] = max(ratios.get(name, 0), ratio)


def _rk4_warmstart_versions_check(actual, expected, ratios):
    for name, target in expected.items():
        segment = {'qacc': 'forward', HISTORY: 'integrate_euler'}.get(name, 'integrate_rk4')
        floor, limit = RK4_WARMSTART_VERSIONS_TOL.lookup(segment, name, 'chip')
        error = abs(actual[name] - target)
        ratio = float(np.max(error / (abs(target) + floor)) / limit)
        assert ratio <= 1, (name, ratio)
        ratios[name] = max(ratios.get(name, 0), ratio)
        _bound('numeric_' + name, error, abs(target), ratios)


@pytest.fixture(scope='module')
def record(tmp_path_factory):
    from neuron_sim.runtime import device as _device
    runs = []
    yield runs
    path = tmp_path_factory.getbasetemp() / 'rk4_warmstart_versions.json'
    path.write_text(json.dumps(dict(target='trn2', core=_device._CORE, G=1, runs=runs), allow_nan=False))


@pytest.mark.parametrize('disabled', [False, True], ids=['warm', 'cold'])
@pytest.mark.parametrize('count,tail_only', [(1, False), (7, False), (129, False), (129, True)])
def test_rk4_history_versions(disabled, count, tail_only, record):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    model, start, iteration, stages, pack, finish, commit = _rk4_warmstart_versions_build(disabled)
    batches = [min(128, count - offset) for offset in range(0, count, 128)]
    indices = np.pad(np.arange(count), (0, -count % 128)).reshape(-1, 128)
    lane = np.arange(count)[:, None]
    initial = dict(qpos=lane / 256, qvel=.25 + lane / 512, act=.5 - lane / 512, time=1 + lane / 256,
                   qacc=1 + lane / 128, qacc_warmstart=np.where(lane % 2, -3., 2.))
    forces = {'A': (6, 8, 10), 'B': (12, 14, 16)}
    events, ratios, choices, commits = [], {}, {}, {}
    record.append(dict(disabled=disabled, count=count, tail_only=tail_only, launches=events,
                         max_error_ratios=ratios, selections=choices, commits=commits))

    def upload(name, value):
        array = np.broadcast_to(value, (count, 1)).astype(np.int32 if name == 'efc_active' else np.float32)
        return [_device._upload_batch(array[rows], name, None) for rows in indices]

    base = {key: upload(key, value) for key, value in initial.items()}
    fixed = {key: upload(key, value) for key, value in dict(M=1, efc_J=1, efc_D=1, efc_active=1,
                                                           efc_frictionloss=0).items()}
    changed_lanes = (lane == count - 1) | (not tail_only)
    prescribed = {branch: [np.where(changed_lanes, force, common)
                           for force, common in zip(values, forces['A'], strict=True)]
                  for branch, values in forces.items()}
    loads = {branch: [upload('force', value) for value in values] for branch, values in prescribed.items()}
    following = upload('next_force', 20)

    def launch(leaf, ports, label):
        names = leaf.output_names or leaf.writes
        fields = {key: ((4 if key == 'rows' else 1,), np.dtype(np.int32 if key in INT else np.float32))
                  for key in names}
        tensors = {key: list(ports[key]) for key in (leaf.input_names or leaf.reads)}
        for key in names:
            tensors.setdefault(key, [None] * len(batches))
        data = _device.DeviceData(count, np.dtype(np.float32), fields, tensors, {})
        launches = []
        _device._launch(model, data, leaf, launches)
        assert data.written == set(names) and [item['nenv'] for item in launches] == batches
        for index, item in enumerate(launches):
            assert item['executed'] == 'chip' and item['kernel'] == leaf.segment and item['seconds'] > 0
            events.append(dict(label=label, batch=index, **item))
        for key, value in initial.items():
            np.testing.assert_array_equal(_read(base[key]), value[indices.ravel()], err_msg='initial ' + key)
        return {name: tensors[name] for name in names}

    def read(slot):
        return _read(slot)[:count]

    def select(label, history, force, velocity, expected):
        inputs = dict(fixed, qacc_warmstart=history, qacc_smooth=force, qfrc_smooth=force, efc_aref=velocity)
        result = launch(start, inputs, label)
        warm, smooth, target = map(read, (history, force, velocity))
        cheaper = (warm - smooth)**2 + (warm - target)**2 <= (smooth - target)**2
        selected = np.where(cheaper & (not disabled), warm, smooth)
        np.testing.assert_array_equal(read(result['qacc']), selected, strict=True, err_msg='CG selection')
        chosen = read(result['qacc'])
        choices[label] = dict(warm_per_batch=[int(np.sum(chosen[offset:offset + 128] != smooth[offset:offset + 128]))
                                              for offset in range(0, count, 128)], first=float(chosen[0, 0]),
                              last=float(chosen[-1, 0]), history_last=float(warm[-1, 0]))
        np.testing.assert_array_equal(warm, expected, err_msg='history version')
        return inputs | result

    def stack(label, rows):
        ports = dict(zip(pack.reads, rows, strict=True))
        result = launch(pack, ports, label)['rows']
        np.testing.assert_array_equal(read(result), np.column_stack(list(map(read, rows))))
        return result

    pending, references, histories = {}, {}, {}
    for branch in ('BA' if count == 7 else 'AB'):
        rates = {'position_rate': [base['qvel']], 'previous_qacc': [base['qacc']], 'previous_act_dot': [base['act']]}
        reference_rates = {key: [initial[name]] for key, name in zip(rates, ('qvel', 'qacc', 'act'), strict=True)}
        for index, stage in enumerate(stages):
            label = f'{branch}/F{index + 1}'
            trial = launch(stage, base | {key: rows[-1] for key, rows in rates.items()}, label)
            dt = RK4_WARMSTART_VERSIONS_STEP * (.5, .5, 1)[index]
            expected = {key: initial[key] + dt * rows[-1] for key, rows in zip(('qpos', 'qvel', 'act'),
                                                                                reference_rates.values(), strict=True)}
            expected['time'] = initial['time'] + dt
            _rk4_warmstart_versions_check({key: read(slot) for key, slot in trial.items()}, expected, ratios)
            force = loads[branch][index]
            np.testing.assert_array_equal(read(force), prescribed[branch][index])
            entry = select(label, base[HISTORY], force, trial['qvel'], initial[HISTORY])
            np.testing.assert_array_equal(read(entry['qacc']) != read(force), (lane % 2 == 0) & (not disabled))
            if index == 1:
                with pytest.raises(AssertionError, match='history version'):
                    select(label + '/wrong', rates['previous_qacc'][-1], force, trial['qvel'], initial[HISTORY])
                assert (choices[label]['first'] == choices[label + '/wrong']['first']) == disabled
            entry.update(dict.fromkeys(('gradold', 'Mgradold', 'searchold'), entry['history']))
            entry['rounds'] = entry['solver_niter']
            result = launch(iteration, entry, label)
            optimum = (prescribed[branch][index] + expected['qvel']) / 2
            acceleration = read(result['qacc']).astype(np.float64)
            _bound('cg_qacc', acceleration - optimum, abs(optimum), ratios)
            rhs = read(force) + read(trial['qvel']).astype(np.float64)
            _bound('cg_residual', 2 * acceleration - rhs, 2 * abs(acceleration) + abs(rhs), ratios)
            for key in ('efc_force', 'qfrc_constraint'):
                target = expected['qvel'] - optimum
                _bound(key, read(result[key]) - target, abs(target), ratios)
            for key, slot, value in zip(rates, (trial['qvel'], result['qacc'], trial['act']),
                                        (expected['qvel'], optimum, expected['act']), strict=True):
                rates[key].append(slot)
                reference_rates[key].append(value)

        packed = {key: stack(branch + '/' + key, rows) for key, rows in rates.items()}
        state = launch(finish, base | packed, branch)
        pending[branch] = state | launch(commit, packed, branch)
        means = {key: (first + 2 * second + 2 * third + last) / 6
                 for key, (first, second, third, last) in reference_rates.items()}
        final = {key: initial[key] + RK4_WARMSTART_VERSIONS_STEP * value for key, value in zip(('qpos', 'qvel', 'act'), means.values(),
                                                                       strict=True)}
        final.update(time=initial['time'] + RK4_WARMSTART_VERSIONS_STEP, qacc=means['previous_qacc'],
                     qacc_warmstart=reference_rates['previous_qacc'][-1])
        actual = {key: read(slot) for key, slot in pending[branch].items()}
        assert set(actual) == set(integrate_rk4.BINDING.writes)
        _rk4_warmstart_versions_check(actual, final, ratios)
        histories[branch] = read(rates['previous_qacc'][-1])
        np.testing.assert_array_equal(actual[HISTORY], histories[branch])
        assert np.all(actual['qacc'] != actual[HISTORY])
        commits[branch] = {key: value[:, 0].tolist() for key, value in actual.items() if key in ('qacc', HISTORY)}
        early = stack(branch + '/early', rates['previous_qacc'][:3] + [rates['previous_qacc'][2]])
        wrong = launch(commit, dict(previous_qacc=early), branch + '/early')
        np.testing.assert_array_equal(read(wrong[HISTORY]), read(rates['previous_qacc'][2]))
        with pytest.raises(AssertionError, match='history version'):
            select(branch + '/early', wrong[HISTORY], following, state['qvel'], histories[branch])
        references[branch] = final

    for branch, output in pending.items():
        _rk4_warmstart_versions_check({key: read(slot) for key, slot in output.items()}, references[branch], ratios)
        select(branch + '/next', output[HISTORY], following, output['qvel'], histories[branch])
        assert (choices[branch + '/next']['first'] == choices[branch + '/early']['first']) == disabled
    for key in ('qpos', 'qvel', 'qacc', HISTORY):
        changed = read(pending['A'][key]) != read(pending['B'][key])
        np.testing.assert_array_equal(changed, changed_lanes)


STAGE_WRENCH_XML = """<mujoco>
  <option integrator="RK4" timestep=".125" gravity="0 0 0"><flag constraint="disable"/></option>
  <worldbody>
    <body>
      <joint axis="0 0 1" armature=".25"/>
      <inertial pos=".25 -.125 0" mass="2" diaginertia=".5 .625 .75"/>
      <body pos=".5 .125 .25">
        <joint axis="0 1 0" pos="-.125 0 .125" armature=".25"/>
        <inertial pos=".375 .125 -.25" mass="1" diaginertia=".25 .375 .5"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
PREPARE = ('kinematics', 'com_pos', 'crb', 'factor_m', 'com_vel', 'rne')
STAGE_WRENCH_SIZES = (1, 7, 129)
LOADS = ('force', 'torque', 'combined')
STAGE_WRENCH_TOL = metrics.Tolerances.load().for_model('*')


@cache
def _stage_wrench_setup():
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    source = mujoco.MjModel.from_xml_string(STAGE_WRENCH_XML)
    model = loader.put_model(source).cast(np.float32)
    kernels = {name: ops.locate(name, 'kernel').build(model) for name in (*PREPARE, 'acceleration')}
    for name, fraction in [('half', .5), ('full', 1)]:
        trial = _rk4_smooth_stage._state_kernel(model, 1, fraction * source.opt.timestep)
        kernels[name] = replace(trial, segment=f'{trial.segment}_{name}')
    return source, model, kernels


def _stage_wrench_check(segment, actual, expected):
    ratios = {}
    for name, value in actual.items():
        floor, limit = STAGE_WRENCH_TOL.lookup(segment, name, 'chip')
        result = metrics.check_array(name, value, expected[name], floor, limit, np.float32)
        assert result.ok, f'{segment}.{name}: {result.line()}'
        ratios[name] = result.err / limit
    return ratios


def _stage_wrench_reference(source, state, wrench):
    frames = []
    for position, velocity, loads in zip(state.qpos, state.qvel, wrench, strict=True):
        frame = mujoco.MjData(source)
        frame.qpos[:] = position
        frame.qvel[:] = velocity
        mujoco.mj_fwdPosition(source, frame)
        mujoco.mj_fwdVelocity(source, frame)
        for body in range(1, source.nbody):
            force, torque = loads[body].astype(np.float64).reshape(2, 3)
            mujoco.mj_applyFT(source, frame, force, torque, frame.xipos[body], body, frame.qfrc_applied)
        mujoco.mj_fwdAcceleration(source, frame)
        frames.append(frame)
    return {name: np.stack([getattr(frame, name) for frame in frames]) for name in
            ('xipos', 'xaxis', 'xanchor', 'cdof', 'subtree_com', 'qfrc_applied', 'qfrc_smooth', 'qacc_smooth')}


def _protect(data, saved):
    from neuron_sim.runtime import device as _device
    for name, value in saved.items():
        assert _device.read_field(data, name).tobytes() == value.tobytes(), name


def _stage_wrench_run(nenv, kind, fault=None):
    from neuron_sim.runtime import device as _device
    source, model, kernels = _stage_wrench_setup()
    start = loader.make_data(model, nenv, np.float32)
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 512
    start.qpos[:] = [.25, -.375] + lane
    start.qvel[:] = [1.25, -.75] - lane
    start.time[:] = .5 + lane[:, 0]
    if kind != 'torque':
        start.xfrc_applied[:, 2, :3] = (1 + lane) * [1, 4, -2]
    if kind != 'force':
        start.xfrc_applied[:, 2, 3:] = (1 + lane) * [2, -1, 3]
    saved = {name: getattr(start, name).copy() for name in ('qpos', 'qvel', 'time', 'xfrc_applied')}
    base = _device.upload(model, start)
    batches = [min(128, nenv - offset) for offset in range(0, nenv, 128)]
    zero = np.zeros_like(saved['xfrc_applied'])
    blank = [_device._upload_batch(np.zeros((128, model.nbody, 6), np.float32), 'xfrc_applied', None)
             for _ in batches]
    records = []
    previous = start
    prior = base
    for stage in ('start', 'half1', 'half2', 'end'):
        events = {}
        ratios = {}
        trial = replace(base, tensors=base.tensors.copy(), spare={}, written=set())

        def launch(name, data, events=events):
            kernel = kernels[name]
            outputs = kernel.output_names if kernel.output_names is not None else kernel.writes
            for field in outputs:
                data.tensors[field] = data.tensors[field].copy() if field in kernel.reads else [None] * len(batches)
            launches = []
            _device._launch(model, data, kernel, launches)
            assert [item['nenv'] for item in launches] == batches
            assert all(item['executed'] == 'chip' and item['kernel'] == kernel.segment for item in launches)
            events.setdefault(kernel.segment, []).extend(item['seconds'] for item in launches)
            _protect(base, saved)
            return {field: _device.read_field(data, field) for field in outputs}

        state = start
        if stage != 'start':
            step = source.opt.timestep * (1 if stage == 'end' else .5)
            trial.tensors.update(position_rate=prior.tensors['qvel'], previous_qacc=prior.tensors['qacc_smooth'])
            actual = launch('full' if stage == 'end' else 'half', trial)
            expected = dict(qpos=start.qpos.astype(float) + step * previous.qvel.astype(float),
                            qvel=start.qvel.astype(float) + step * previous.qacc_smooth.astype(float),
                            time=start.time.astype(float) + step)
            ratios['integrate_rk4'] = _stage_wrench_check('integrate_rk4', actual, expected)
            state = start.replace(**actual)
        for name in PREPARE:
            actual = launch(name, trial)
            numpy_ref = ops.locate(name, 'reference').run(model, state)
            ratios[name] = _stage_wrench_check(name, actual, {key: getattr(numpy_ref, key) for key in actual})
            state = state.replace(**actual)
        if stage == 'start':
            initial_geometry = {key: trial.tensors[key] for key in ('xipos', 'cdof', 'subtree_com')}
        elif fault == 'stale':
            trial.tensors.update(initial_geometry)
        elif fault == 'omit_torque':
            partial = saved['xfrc_applied'].copy()
            partial[:, :, 3:] = 0
            trial.tensors['xfrc_applied'] = _device.upload(model, start.replace(xfrc_applied=partial)).tensors[
                'xfrc_applied']
        elif fault in ('xfrc_applied', 'qpos'):
            _device.write(base, fault, np.array([0]), np.zeros_like(saved[fault][:1]), Recorder())
        loaded = launch('acceleration', trial)
        loaded_reference = _stage_wrench_reference(source, state, saved['xfrc_applied'])
        ratios['loaded'] = _stage_wrench_check('acceleration', loaded, loaded_reference)
        _protect(trial, {'xfrc_applied': saved['xfrc_applied'], 'qpos': state.qpos})
        for name, keys in [('kinematics', ('xipos', 'xaxis', 'xanchor')), ('com_pos', ('cdof', 'subtree_com'))]:
            ratios[name + '_C'] = _stage_wrench_check(name, {key: getattr(state, key) for key in keys}, loaded_reference)
        off = replace(trial, tensors=trial.tensors | {'xfrc_applied': blank}, spare={}, written=set())
        withdrawn = launch('acceleration', off)
        unloaded = _stage_wrench_reference(source, state, zero)
        ratios['withdrawn'] = _stage_wrench_check('acceleration', withdrawn, unloaded)
        _protect(off, {'xfrc_applied': zero, 'qpos': state.qpos})
        projection = loaded['qfrc_smooth'].astype(float) - withdrawn['qfrc_smooth']
        bound = 16 * np.finfo(np.float32).eps * (abs(loaded_reference['qfrc_smooth']) + abs(unloaded['qfrc_smooth']) + 1)
        ratio = float(np.max(abs(projection - loaded_reference['qfrc_applied']) / bound))
        assert ratio <= 1, ratio
        records.append(dict(stage=stage, chip_seconds=events, chip_ratios=ratios, delta_ratio=ratio,
                            qpos=state.qpos[0].tolist(), projected=projection[0].tolist(),
                            projected_C=loaded_reference['qfrc_applied'][0].tolist(),
                            loaded=loaded['qfrc_smooth'][0].tolist(), withdrawn=withdrawn['qfrc_smooth'][0].tolist()))
        previous = state.replace(**loaded)
        prior = trial
        if stage == 'half1':
            first, first_bound = projection, bound
        elif stage == 'half2':
            difference = abs(projection - first)
            assert np.all(np.any(difference > first_bound + bound, axis=1))
            change = np.max(difference, axis=1)
    return dict(nenv=nenv, load=kind, batches=batches, min_half_change=float(change.min()), stages=records)


@pytest.mark.parametrize('nenv', STAGE_WRENCH_SIZES)
@pytest.mark.parametrize('kind', LOADS)
def test_stage_wrench(nenv, kind):
    _stage_wrench_run(nenv, kind)


@pytest.mark.parametrize('fault', ['stale', 'omit_torque', 'xfrc_applied', 'qpos'])
def test_reject_fault(fault):
    message = fault if fault in ('xfrc_applied', 'qpos') else r'acceleration\.qfrc_smooth:'
    with pytest.raises(AssertionError, match=message):
        _stage_wrench_run(7, 'combined', fault)


SEGMENT = segments.get('integrate_rk4')
RULES = metrics.Tolerances.load()
STREAMS = ('still0', 'moving1', 'still1', 'moving0')


@cache
def _stage_clock_setup(step):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    source = loader.compile_source(f'''<mujoco>
      <option integrator="RK4" timestep="{step}" gravity="0 0 0"/>
      <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      <actuator><general joint="slide" dyntype="integrator"/></actuator>
    </mujoco>''')
    model = loader.put_model(source).cast(np.float32)
    half = _rk4_smooth_stage._state_kernel(model, 1, model.opt.timestep / 2)
    full = _rk4_smooth_stage._state_kernel(model, 1, model.opt.timestep)
    leaves = (replace(half, segment='rk4_stage_state_half'), replace(full, segment='rk4_stage_state_full'),
              _rk4_plan._finish(model, 1))
    return source, model, (None, leaves[0], leaves[0], leaves[1], leaves[2])


def _stage_clock_reference(model, nenv, key):
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 256
    moving = key.startswith('moving')
    scale = (1 + lane) * moving
    acc = [scale * value for value in (2, -3, 4, -1)]
    dot = [scale * value for value in (-1, 3, 2, -4)]
    initial = loader.make_data(model, nenv, np.float32).replace(
        qpos=lane - .25, qvel=scale * 1.5, act=lane + .125, qacc=acc[0], act_dot=dot[0],
        time=lane[:, 0] + (.375 if key.endswith('0') else 2.25))
    frames = [initial]

    def forward(_, state):
        index = len(frames)
        frames.append(state)
        return state.replace(qacc=acc[index], act_dot=dot[index])

    final = integrate_rk4.run(model, initial, forward=forward)
    assert len(frames) == 4
    frames.append(final)
    return frames, acc, dot


def _upload(values):
    from neuron_sim.runtime import device as _device
    fields, tensors = {}, {}
    for name, value in values.items():
        fields[name] = (value.shape[1:], value.dtype)
        padded = np.concatenate((value, np.broadcast_to(value[0], (-len(value) % 128, *value.shape[1:]))))
        tensors[name] = [_device._upload_batch(batch, name, None)
                         for batch in padded.reshape(-1, 128, *value.shape[1:])]
    return fields, tensors


def _resident(initial):
    from neuron_sim.runtime import device as _device
    fields, tensors = _upload({name: getattr(initial, name) for name in SEGMENT.writes})
    return _device.DeviceData(initial.nenv, initial.dtype, fields, tensors, {})


def _stage_clock_launch(model, leaf, base, clock, rates, previous):
    from neuron_sim.runtime import device as _device
    fields, tensors = _upload(rates)
    if previous is not None:
        fields['position_rate'] = previous.fields['qvel']
        tensors['position_rate'] = previous.tensors['qvel'].copy()
    for name in SEGMENT.writes:
        tensors[name] = (clock if name == 'time' else base).tensors[name].copy()
    result = _device.DeviceData(base.nenv, base.dtype, base.fields | fields, tensors, {})
    launches = []
    _device._launch(model, result, leaf, launches)
    assert result.written == set(SEGMENT.writes)
    assert [event['nenv'] for event in launches] == [min(128, base.nenv - start) for start in range(0, base.nenv, 128)]
    assert all(event['executed'] == 'chip' and event['kernel'] == leaf.segment for event in launches)
    return result, launches


def _stage_clock_check(source, result, expected, clock):
    from neuron_sim.runtime import device as _device
    actual = {name: _device.read_field(result, name) for name in SEGMENT.writes}
    dense = [{'dense': {name: getattr(expected, name)[row] for name in SEGMENT.writes}} for row in range(result.nenv)]
    case = runner.Case(SEGMENT, 'integrate_rk4', '*', '', '', result.nenv, 0, 0, 1, source, source, [], dense, {})
    checks = runner.compare(case, actual, RULES, 'chip', 'float32')
    assert {check.field for check in checks} == set(SEGMENT.writes)
    for check in checks:
        assert check.ok and check.n == result.nenv, f'{check.field}: {check.line()}'
    np.testing.assert_array_equal(actual['time'], clock)
    return actual, {check.field: check.err for check in checks}


def _stage_clock_run(nenv, step, replay, fault=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    source, model, leaves = _stage_clock_setup(step)
    references = {key: _stage_clock_reference(model, nenv, key) for key in STREAMS}
    bases = {key: _resident(frames[0]) for key, (frames, _, _) in references.items()}
    public = bases.copy()
    snapshots = {(key, 0): base for key, base in bases.items()}
    clocks = {key: [frames[0].time + np.float32(offset) for offset in (0, step / 2, step / 2, step, step)]
              for key, (frames, _, _) in references.items()}
    events, resources, worst = [], {}, dict.fromkeys(SEGMENT.writes, 0.)
    sequence = (1, 1, 2, 1, 3, 4, 2) if replay else (1, 2, 3, 4)
    for turn, stage in enumerate(sequence):
        for key in (STREAMS if turn % 2 == 0 else reversed(STREAMS)):
            frames, acc, dot = references[key]
            previous = snapshots[key, stage - 1]
            if stage == 4:
                velocities = [_device.read_field(snapshots[key, index], 'qvel') for index in range(4)]
                rates = {name: np.stack(rows, axis=1)
                         for name, rows in zip(_rk4_plan.RATES, (velocities, acc, dot), strict=True)}
                previous = None
            else:
                rates = dict(previous_qacc=acc[stage - 1], previous_act_dot=dot[stage - 1])
            clock = bases[key]
            if key == 'moving0' and fault == 'other_start' and stage == 2:
                clock = bases['moving1']
            if key == 'moving0' and fault == 'double' and stage == 4:
                clock = snapshots[key, 3]
            result, launches = _stage_clock_launch(model, leaves[stage], bases[key], clock, rates, previous)
            actual, errors = _stage_clock_check(source, result, frames[stage], clocks[key][stage])
            for name, error in errors.items():
                worst[name] = max(worst[name], error)
            if (key, stage) in snapshots:
                for name, value in actual.items():
                    np.testing.assert_array_equal(value, _device.read_field(snapshots[key, stage], name))
            snapshots[key, stage] = result
            if stage == 4:
                public[key] = result
            for stream, state in public.items():
                committed = (stream, 4) in snapshots
                np.testing.assert_array_equal(_device.read_field(state, 'time'), clocks[stream][4 if committed else 0])
            launch = launches[0]
            resources[launch['kernel']] = {name: launch[name] for name in ('executed', 'instructions', 'sbuf_peak')}
            events.append([key, stage, float(actual['time'][-1]), float(_device.read_field(public[key], 'time')[-1]),
                           float(actual['qpos'][-1, 0]), [entry['seconds'] for entry in launches]])
    for stage in range(5):
        for motion in ('still', 'moving'):
            early, late = (snapshots[motion + suffix, stage] for suffix in '01')
            for name in ('qpos', 'qvel', 'act'):
                np.testing.assert_array_equal(_device.read_field(early, name), _device.read_field(late, name))
            assert np.all(_device.read_field(early, 'time') < _device.read_field(late, 'time'))
    for key, base in bases.items():
        _stage_clock_check(source, base, references[key][0][0], clocks[key][0])
        final = _device.read_field(public[key], 'qpos')
        if key.startswith('still'):
            np.testing.assert_array_equal(final, _device.read_field(base, 'qpos'))
        else:
            assert np.all(final != _device.read_field(snapshots[key, 3], 'qpos'))


@pytest.mark.parametrize('nenv,step', [(1, .03125), (7, .0125), (128, .0125), (129, .03125)])
@pytest.mark.parametrize('replay', [False, True])
def test_independent_clocks(nenv, step, replay):
    _stage_clock_run(nenv, step, replay)


@pytest.mark.parametrize('fault', ['other_start', 'double'])
def test_reject_wrong_clock(fault):
    with pytest.raises(AssertionError, match='^time:'):
        _stage_clock_run(129, .03125, False, fault)


def _launch(model, initial, leaf, args, log):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    assert leaf.sbuf_peak <= _conv.CAPACITY
    batch = _device.DeviceData(128, initial.dtype, {}, {}, {})
    inputs = dict(zip(_rk4_plan._inputs(leaf), args, strict=True))
    for name, array in inputs.items():
        batch.fields[name] = array.shape[1:], array.dtype
        batch.tensors[name] = [_device._upload_batch(array, name, None)]
    outputs = _rk4_plan._outputs(leaf)
    for name in outputs:
        if name not in inputs:
            field = getattr(initial, name)
            batch.fields[name] = (1, *field.shape[1:]), field.dtype
            batch.tensors[name] = [None]
    original = {name: batch.tensors[name][0] for name in ('act', 'ctrl') if name in inputs}
    before = len(log)
    _device._launch(model, batch, leaf, log)
    assert len(log) == before + 1 and log[-1]['executed'] == 'chip'
    assert batch.written == set(outputs)
    for name, tensor in original.items():
        np.testing.assert_array_equal(tensor.numpy(), inputs[name])
    return tuple(_device.read_field(batch, name) for name in outputs)


def _kernels(model):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.actuation.core.actuation import kernel as actuation
    scalar, projection = advance_tables(model)
    assert projection is None
    half, full = (replace(_rk4_smooth_stage._state_kernel(model, 1, model.opt.timestep * fraction),
                          segment=f'rk4_stage_state_{label}') for fraction, label in ((.5, 'half'), (1, 'full')))
    return actuation.build(model), half, full, _rk4_plan._finish(scalar, 1)


def _chain(model, initial, kernels, log):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    drive, half, full, finish = kernels
    start, ctrl = initial.act.copy(), initial.ctrl.copy()
    current = initial
    stages, history = [], []
    batches = (initial.nenv + 127) // 128
    offset = len(log)

    def launch(leaf, *args):
        first = (len(log) - offset) % batches * 128
        rows = slice(first, first + 128)
        valid = len(start[rows])
        ports = dict(zip(_rk4_plan._inputs(leaf), args, strict=True))
        expected = current.act if leaf is drive else start
        np.testing.assert_array_equal(ports['act'].reshape(128, 2)[:valid], expected[rows])
        if leaf is drive:
            np.testing.assert_array_equal(ports['ctrl'].reshape(128, 4)[:valid], ctrl[rows])
        else:
            prior = stages if leaf is finish else stages[-1:]
            np.testing.assert_array_equal(ports['previous_act_dot'].reshape(128, -1, 2)[:valid],
                                          np.stack([stage['act_dot'][rows] for stage in prior], axis=1))
        return _launch(model, initial, leaf, args, log)

    for state in (None, half, half, full):
        if state is not None:
            ports = dict(zip(_rk4_plan.RATES, history[-1], strict=True))
            current = initial.replace(**_rk4_plan._bind(state, initial, launch, **ports))
        values = _rk4_plan._bind(drive, current, launch)
        stages.append(dict(act=current.act.copy(), **values))
        history.append((current.qvel, values['qfrc_actuator'], values['act_dot']))
    rates = {name: np.stack(values, axis=1)
             for name, values in zip(_rk4_plan.RATES, zip(*history, strict=True), strict=True)}
    final = _rk4_plan._bind(finish, initial, launch, **rates)
    np.testing.assert_array_equal(initial.act, start)
    np.testing.assert_array_equal(initial.ctrl, ctrl)
    assert len(log) - offset == 8 * batches
    return stages, final, rates


def _verify(stages, final, expected):
    targets, weighted, end = expected
    for actual, target in zip(stages, targets, strict=True):
        reference._check('integrate_rk4', actual, target, ('act',))
        reference._check('actuation', actual, target, reference.FORCES)
    reference._check('integrate_rk4', final, {'act': weighted}, ('act',))
    reference._check('integrate_rk4', final, end, ('act',))


@cache
def _rk4_actuation_derivative_chain_setup(step):
    mjm, _, sources, _ = reference._case(129)
    mjm.opt.timestep = step
    sources[5].ctrl[1] = sources[5].act[0]
    model = loader.put_model(mjm).cast(np.float32)
    return mjm, model, sources, _kernels(model)


@pytest.fixture(scope='module', params=[.03125, .015625])
def setup(request):
    return _rk4_actuation_derivative_chain_setup(request.param)


def _sequence(setup, count, log):
    mjm, model, sources, kernels = setup
    runs = []
    for variant in ('A', 'B', 'motors', 'A'):
        inputs = [copy(source) for source in sources[:count]]
        for source in inputs:
            if variant == 'B':
                source.act[:] *= -.5
                source.ctrl[[1, 3]] *= -1
            elif variant == 'motors':
                source.ctrl[[0, 2]] += [.5, -.25]
            source.act_dot[:] = [91, -73]
        data = loader.put_data(mjm, inputs, model, np.float32)
        stages, final, rates = _chain(model, data, kernels, log)
        expected = reference._reference(mjm, inputs)
        _verify(stages, final, expected)
        runs.append((stages, final))
    return runs, data, rates, expected[1]


@pytest.fixture(scope='module', params=[1, 7, 129])
def sequence(setup, request):
    return _sequence(setup, request.param, [])


def test_distinct_derivatives(sequence):
    runs, data, _, _ = sequence
    for stages, _ in runs:
        for channel in range(2):
            assert len({stage['act_dot'][-1, channel] for stage in stages}) == 4
    np.testing.assert_array_equal(data.act_dot, np.broadcast_to([91, -73], data.act_dot.shape))
    assert not np.array_equal(runs[0][1]['act'], runs[1][1]['act'])
    if data.nenv > 1:
        stages, final = runs[0]
        stationary = data.act == data.ctrl[:, 1::2]
        assert stationary[5, 0] and not stationary[5, 1]
        assert final['act'][5, 1] != data.act[5, 1]
        for stage in stages:
            np.testing.assert_array_equal(stage['act_dot'][stationary], 0)
            np.testing.assert_array_equal(stage['act'][stationary], data.act[stationary])
        np.testing.assert_array_equal(final['act'][stationary], data.act[stationary])


def test_stateless_isolation(sequence):
    baseline, _, motors, _ = sequence[0]
    for first, changed in zip(baseline[0], motors[0], strict=True):
        for name in ('act', 'act_dot'):
            np.testing.assert_array_equal(first[name], changed[name])
        assert np.all(first['actuator_force'][:, ::2] != changed['actuator_force'][:, ::2])
        np.testing.assert_array_equal(first['actuator_force'][:, 1::2], changed['actuator_force'][:, 1::2])
    np.testing.assert_array_equal(baseline[1]['act'], motors[1]['act'])


def test_interleaved_replay(sequence):
    first, _, _, repeat = sequence[0]
    for original, replay in zip([*first[0], first[1]], [*repeat[0], repeat[1]], strict=True):
        for name in original:
            np.testing.assert_array_equal(original[name], replay[name])


def _reject(setup, sequence, fault, log):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    _, model, _, kernels = setup
    runs, data, rates, weighted = sequence
    stages, final = runs[-1]
    reference._check('integrate_rk4', final, {'act': weighted}, ('act',))
    corrupted = {name: value.copy() for name, value in rates.items()}
    if fault == 'reuse_k1':
        corrupted['previous_act_dot'][-1, 1:] = stages[0]['act_dot'][-1]
    else:
        activation = data.act.copy()
        activation[-1] = stages[-1]['act'][-1]
        data = data.replace(act=activation)

    def launch(leaf, *args):
        return _launch(model, data, leaf, args, log)

    wrong = _rk4_plan._bind(kernels[-1], data, launch, **corrupted)
    np.testing.assert_array_equal(wrong['act'][:-1], final['act'][:-1])
    with pytest.raises(AssertionError, match='act:'):
        reference._check('integrate_rk4', wrong, {'act': weighted}, ('act',))
    return wrong['act'][-1].tolist()


@pytest.mark.parametrize('fault', ['reuse_k1', 'early_write'])
def test_reject_bad_commit(setup, sequence, fault):
    _reject(setup, sequence, fault, [])


FIELDS = ('qpos', 'qvel', 'act')
DT = 0.125


@cache
def _leaves(active):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    bodies = ''.join(f'<body><joint name="s{index}" type="slide" damping="1"/>'
                     '<geom type="sphere" size=".1" mass="1" contype="0" conaffinity="0"/></body>'
                     for index in range(3))
    drives = ''.join(f'<general joint="s{index}" dyntype="filter" dynprm="1"/>'
                     for index in range(3)) if active else ''
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco><option gravity="0 0 0" integrator="RK4" timestep="{DT}"/>'
        f'<worldbody>{bodies}</worldbody><actuator>{drives}</actuator></mujoco>')
    model = loader.put_model(mjm).cast(np.float32)
    assert model.na == (3 if active else 0)
    scalar, projection = advance_tables(model)
    assert projection is None
    half = _rk4_smooth_stage._state_kernel(model, 1, DT / 2)
    full = replace(_rk4_smooth_stage._state_kernel(model, 1, DT), segment='rk4_stage_full')
    return mjm, model, (half, half, full, _rk4_plan._finish(scalar, 1))


def _initial(nenv, na):
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 256
    channels = np.array([1, -2, 3], np.float32) + lane
    return dict(qpos=channels / 4, qvel=-channels / 2, act=channels[:, :na] / 8, time=1 + lane)


def _rk4_snapshot_versions_upload(values):
    from neuron_sim.runtime import device as _device
    data = _device.DeviceData(len(values['time']), np.dtype(np.float32), {}, {}, {})
    for name, value in values.items():
        if value.size:
            data.fields[name] = (value.shape[1:], value.dtype)
            data.tensors[name] = _batches(name, value)
    return data


def _batches(name, value):
    from neuron_sim.runtime import device as _device
    padded = np.pad(value, [(0, -len(value) % 128)] + [(0, 0)] * (value.ndim - 1), mode='edge')
    return [_device._upload_batch(batch, name, None) for batch in padded.reshape(-1, 128, *value.shape[1:])]


def _snapshot(data, expected):
    from neuron_sim.runtime import device as _device
    for name, value in expected.items():
        if value.size:
            assert _device.read_field(data, name).tobytes() == value.tobytes(), name


def _drive(branch, stage):
    scale = (1 if branch == 'A' else -1) * (1, 3, -2, 5)[stage]
    return scale * np.array([2, -3, 4], np.float32), scale * np.array([-1, 2, 3], np.float32)


def _forward(mjm, state, branch, stage):
    force, ctrl = _drive(branch, stage)
    data = mujoco.MjData(mjm)
    acceleration = np.empty_like(state['qvel'])
    activation = np.empty_like(state['act'])
    for index, velocity in enumerate(state['qvel']):
        data.time = state['time'][index, 0]
        data.qpos[:], data.qvel[:], data.act[:] = state['qpos'][index], velocity, state['act'][index]
        data.qfrc_applied[:], data.ctrl[:] = force, ctrl[:mjm.na]
        mujoco.mj_forward(mjm, data)
        acceleration[index], activation[index] = data.qacc, data.act_dot
    return dict(qpos=state['qvel'].copy(), qvel=acceleration, act=activation)


def _rk4_snapshot_versions_reference(initial, branch):
    state = initial
    history = []
    for stage, fraction in enumerate((0.5, 0.5, 1., 1.)):
        force, ctrl = _drive(branch, stage)
        act = state['act']
        acceleration = force - state['qvel'] + (act if act.size else 0)
        row = dict(qpos=state['qvel'], qvel=acceleration, act=ctrl[:act.shape[1]] - act)
        history.append(row)
        rates = row if stage < 3 else {
            name: sum(weight * item[name].astype(np.float64)
                      for weight, item in zip((1, 2, 2, 1), history, strict=True)) / 6 for name in FIELDS}
        state = {name: (initial[name] + DT * fraction * rates[name]).astype(np.float32) for name in FIELDS}
        state['time'] = initial['time'] + DT * fraction
        yield row, state


def _rk4_snapshot_versions_launch(model, leaf, base, rates, launches):
    from neuron_sim.runtime import device as _device
    data = _device.DeviceData(base.nenv, base.dtype, base.fields.copy(),
                              {name: list(parts) for name, parts in base.tensors.items()}, {})
    for name, value in rates.items():
        if value.size:
            data.fields[name] = (value.shape[1:], value.dtype)
            data.tensors[name] = _batches(name, value)
    assert set(data.tensors) == set(leaf.reads)
    _snapshot(data, rates)
    records = []
    _device._launch(model, data, leaf, records)
    assert [item['nenv'] for item in records] == [min(128, base.nenv - start) for start in range(0, base.nenv, 128)]
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in records)
    assert data.written == set(leaf.writes)
    launches.extend(records)
    _snapshot(data, rates)
    return data


def _check_history(result, expected_rows):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    for port, name in zip(_rk4_plan.RATES, FIELDS, strict=True):
        if expected_rows[0][name].size:
            values = _device.read_field(result, port)
            for stage, expected in enumerate(expected_rows):
                assert values[:, stage].tobytes() == expected[name].tobytes(), f'{port} k{stage + 1}'
            assert all(np.all(np.any(left != right, axis=1))
                       for left, right in combinations(values.transpose(1, 0, 2), 2)), port


def _rk4_snapshot_versions_run(nenv, active, order, launches, fault=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing
    mjm, model, leaves = _leaves(active)
    initial = _initial(nenv, model.na)
    base = _rk4_snapshot_versions_upload(initial)
    versions = [(base, initial)]
    errors = dict.fromkeys(initial, 0.)
    previous = {}
    for sequence in (order, order[::-1]):
        states = dict.fromkeys(sequence, initial)
        rows = {branch: [] for branch in sequence}
        expected_rows = {branch: [] for branch in sequence}
        references = {branch: _rk4_snapshot_versions_reference(initial, branch) for branch in sequence}
        trials = {}
        for stage, leaf in enumerate(leaves):
            for branch in sequence:
                expected_row, expected = next(references[branch])
                expected_rows[branch].append(expected_row)
                row = _forward(mjm, states[branch], branch, stage)
                for name in FIELDS:
                    np.testing.assert_array_equal(row[name], expected_row[name],
                                                  err_msg=f'{branch} k{stage + 1} {name}')
                rows[branch].append(row)
                rates = {port: row[name] if stage < 3 else np.stack([item[name] for item in rows[branch]], axis=1)
                         for port, name in zip(_rk4_plan.RATES, FIELDS, strict=True)}
                source = replace(base, tensors=base.tensors.copy())
                if fault == 'trial_velocity' and stage == 1:
                    source.tensors['qvel'] = trials[branch].tensors['qvel']
                if fault == 'trial_activation' and stage == 3:
                    source.tensors['act'] = trials[branch].tensors['act']
                if stage == 3 and fault in ('swap_act_dot', 'equal_weights'):
                    indices = [1, 0, 2, 3] if fault == 'swap_act_dot' else [0, 2, 1, 3]
                    rates['previous_act_dot'] = rates['previous_act_dot'][:, indices]
                result = _rk4_snapshot_versions_launch(model, leaf, source, rates, launches)
                if fault == 'double' and stage == 3:
                    result = _rk4_snapshot_versions_launch(model, leaf, result, rates, launches)
                for resident, frozen in versions:
                    _snapshot(resident, frozen)
                actual = {name: _device.read_field(result, name) for name in leaf.writes}
                if not active:
                    actual['act'] = np.empty((nenv, 0), np.float32)
                _testing.assert_kernel_fields('integrate_rk4', '*', actual, expected)
                if stage == 3:
                    _check_history(result, expected_rows[branch])
                for name, value in actual.items():
                    errors[name] = max(errors[name], float(abs(value - expected[name]).max(initial=0)))
                key = branch, stage
                if key in previous:
                    _snapshot(result, previous[key])
                previous[key] = actual
                versions.append((result, actual))
                states[branch], trials[branch] = actual, result
            for name in ('qvel', 'act') if active else ('qvel',):
                assert np.all(states['A'][name] != states['B'][name]), name
    assert len(launches) == 16 * ((nenv + 127) // 128)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('order', ['AB', 'BA'])
def test_snapshot_versions(nenv, active, order):
    _rk4_snapshot_versions_run(nenv, active, order, [])


@pytest.mark.parametrize(('fault', 'pattern', 'count'), [
    ('trial_velocity', '^qvel: .* > ', 6),
    ('trial_activation', '^act: .* > ', 14),
    ('swap_act_dot', '^act: .* > ', 14),
    ('equal_weights', '^previous_act_dot k2', 14),
    ('double', '^qpos: .* > ', 16),
])
def test_reject_wrong_version(fault, pattern, count):
    launches = []
    with pytest.raises(AssertionError, match=pattern):
        _rk4_snapshot_versions_run(129, True, 'AB', launches, fault)
    assert len(launches) == count
