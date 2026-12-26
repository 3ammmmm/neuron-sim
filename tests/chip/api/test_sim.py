"""Exercise the public capability loader, resident measurements and grading on chip.

Public Trainium steps, sensor ownership and sampling-time regressions.
Resident publication, same-frame C checks and negative controls. End-to-end channel ownership, fault
detection and resident partial reset. Public state and dispatch contracts, not whole-step physics tests.
"""

import json
import sys
from copy import deepcopy
from dataclasses import fields, replace
from functools import cache
from math import prod
from types import ModuleType
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import flags, launcher, layout, loader, plan
from neuron_sim.sim import Sim
from tests.support import extension_case_runner as gate
from tests.support import fixtures as testing
from tests.support import score_merge as scoring
from tests.support.cases import batch_views_sequence as sequence_batch_views
from tests.support.cases import capability_extension_cases as protocol
from tests.support.cases import sensors_sequence as sequence
from tests.support.cases import tendon_sequence as seq
from tests.support.cases import touch_capability as touch
from tests.support.extension_case_runner import check_step, digest
from tests.support.extension_case_runner import compare as compare_touch, measure as measure_touch, warm_up
from tests.support.fixtures import assert_fields
from tests.support.score_merge import GENERIC, SOLVER
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

SEED = 19
LEVELS = ('3', '4')


@pytest.fixture(scope='module')
def kernel_scope():
    previous = registry._PROVIDED.get(('kernel', protocol.ADVANCE.binding.segment))
    yield
    if previous is None:
        registry._PROVIDED.pop(('kernel', protocol.ADVANCE.binding.segment), None)
    launcher.set_recorder(None)


@pytest.fixture(scope='module')
def history():
    return next(protocol.cases(protocol.CAPABILITY, SEED))


@pytest.fixture(scope='module')
def run():
    original_warm_up, original_measure, reset = gate.warm_up, gate.measure, Sim.reset
    events = []
    entries = {}
    score = protocol.score

    def observed_score(**kwargs):
        entries[kwargs['level'], kwargs['frame']] = kwargs['entry']
        return score(**kwargs)

    def warm(case, **kwargs):
        sim, allocations = original_warm_up(case, **kwargs)
        events.append(('warm', sim, sim.read(*case['outputs'])))
        return sim, allocations

    def restore(sim, *args, **kwargs):
        if events and events[-1][1] is sim:
            events.append(('reset', sim, None))
        return reset(sim, *args, **kwargs)

    def measured(sim, nenv, required):
        sample = original_measure(sim, nenv, required)
        events.append(('measure', sim, sample))
        return sample

    with (patch.object(gate, 'warm_up', warm), patch.object(gate, 'measure', measured),
          patch.object(Sim, 'reset', restore), patch.object(protocol, 'score', observed_score),
          patch.object(scoring, 'merge_scores', wraps=scoring.merge_scores) as merge):
        report = gate.run(protocol.CAPABILITY, protocol.__name__, seed=SEED)
    merge.assert_called_once()
    return report, events, entries, merge.call_args.kwargs


@pytest.fixture(scope='module')
def history_record(run):
    return run[0]['project_specific']['history']


def test_module_and_project_boundary(kernel_scope, run):
    report = run[0]
    assert report['capability'] == 'extension_protocol' and report['case_module'] == protocol.__name__
    assert report['seed'] == SEED and report['levels'] == list(LEVELS)
    assert report['segment_records'] == {}
    assert set(report['project_specific']) == {'history', 'legacy'}
    with pytest.raises(ValueError, match='extension_protocol'):
        gate.run('other', protocol.__name__)


def test_independent_warmup_and_restore(kernel_scope, run, history_record, history):
    events = run[1]
    count = len(history['frames'])
    instances = []
    for index, level in enumerate(LEVELS):
        start = index * (count + 2)
        group = events[start:start + count + 2]
        assert [event[0] for event in group] == ['warm', 'reset', *(['measure'] * count)]
        _, sim, warm = group[0]
        instances.append(sim)
        assert all(event[1] is sim for event in group)
        result = history_record['levels'][level]
        assert result['warmup_allocations']['tensors'] > 0 and result['warmup_allocations']['bytes'] > 0
        for event, sample in zip(group[2:], result['frames'], strict=True):
            assert event[2] is sample
        first = result['frames'][0]
        for name in ('memory', 'qvel', 'time', 'qacc_warmstart'):
            assert gate.digest(warm[name]) != first['entry_sha256'][name]
            assert gate.digest(warm[name]) == first['actual_sha256'][name]
    assert instances[0] is not instances[1]


@pytest.mark.parametrize('level', LEVELS)
def test_continuous_public_state(kernel_scope, history_record, history, level):
    samples = history_record['levels'][level]['frames']
    initial_state = history['inputs'] | history['initial'] | {'qacc_warmstart': np.zeros_like(history['inputs']['qvel'])}
    expected = {name: gate.digest(value) for name, value in initial_state.items()}
    assert len(samples) == len(history['frames']) >= 3
    for sample, drive in zip(samples, history['frames'], strict=True):
        expected.update({name: gate.digest(value) for name, value in drive.items()})
        assert sample['entry_sha256'] == expected
        assert set(sample['actual_sha256']) == set(history['outputs'])
        for name in ('memory', 'qvel', 'qpos', 'time'):
            assert sample['actual_sha256'][name] != expected[name]
        assert sample['actual_sha256']['qacc'] == expected['qfrc_applied']
        expected.update({name: sample['actual_sha256'][name] for name in initial_state})


def _check_resident(sample, case):
    gate.check_step(sample, case['nenv'], case['segments'])
    accounting = sample['accounting']
    assert accounting['host_copies'] == accounting['host_segments'] == 0
    assert accounting['copies'] == {'in': 0, 'out': 0}
    assert accounting['totals']['bytes_in'] == accounting['totals']['bytes_out'] == 0
    assert len(sample['execute_seconds']) == len(accounting['launches']) > 0
    assert all(launch['executed'] == 'chip' for launch in accounting['launches'])
    assert accounting['totals']['instruction_calls'] == accounting['total_segments']
    assert 0 < accounting['totals']['sbuf_peak'] <= 212984


def test_every_frame_launched(kernel_scope, history_record, history):
    assert history_record['device'] == 'trn' and history_record['required_segments'] == ['slider_advance']
    for level in LEVELS:
        for sample in history_record['levels'][level]['frames']:
            _check_resident(sample, history)
            launches = sample['accounting']['launches']
            assert [item['nenv'] for item in launches if item['kernel'] == 'slider_advance'] == [history['nenv']]


def test_scores_cover_every_exit(kernel_scope, history_record, history):
    scores = history_record['scores']
    assert scores['ok'] and not scores['failures']
    for level in LEVELS:
        for frame in range(len(history['frames'])):
            rows = [row for row in scores['checks'] if (row['level'], row['frame']) == (level, frame)]
            generic = [row['fields'][0] for row in rows if row['source'] == GENERIC]
            assert sorted(generic) == sorted(['memory', 'qpos', 'qvel', 'time', 'qacc_warmstart'])
            solves = [row for row in rows if row['source'] == SOLVER]
            assert sorted(row['env'] for row in solves) == list(range(history['nenv']))
            for row in solves:
                assert {item['field'] for item in row['results']} == {'solve:qacc', 'solve:qfrc_constraint'}
            assert all(item['ok'] for row in rows for item in row['results'])


def test_legacy_single_step(kernel_scope, run):
    report = run[0]
    _, case = protocol.cases(protocol.CAPABILITY, SEED)
    assert not {'frames', 'extensions', 'specialty'} & case.keys()
    legacy = report['project_specific']['legacy']
    assert 'scores' not in legacy
    for level in LEVELS:
        sample = legacy['levels'][level]
        assert 'frames' not in sample and set(sample['checks']) == set(case['outputs'])
        _check_resident(sample, case)
        assert 'slider_advance' not in sample['accounting']['segments']


@pytest.mark.parametrize(('fault', 'message'), [
    ('previous', 'memory'), ('no_history', 'memory'), ('qvel', 'qvel'),
    ('qacc', 'solve:qacc'), ('qfrc_constraint', 'solve:qfrc_constraint'),
])
def test_corrupt_public_exit(kernel_scope, run, fault, message):
    entries, captured = run[2:]
    data = deepcopy(captured)
    first, second = data['frames'][:2]
    assert (second.level, second.frame) == ('3', 1)
    if fault == 'previous':
        second.actual.update(first.actual)
    elif fault == 'no_history':
        second.actual['memory'] = second.actual['qvel'].copy()
    else:
        second.actual[fault][-1] += 1e6
    data['results'] = [row for row in data['results'] if (row.level, row.frame) != ('3', 1)]
    data['results'].extend(protocol.score(level='3', frame=1, entry=entries['3', 1], actual=second.actual))
    merged = scoring.merge_scores(**data)
    assert not merged['ok']
    failures = merged['failures']
    assert {(row['level'], row['frame']) for row in failures} == {('3', 1)}
    assert message in {item['field'] for row in failures for item in row['results']}
    if fault != 'previous':
        assert {row['source'] for row in failures} == {SOLVER if message.startswith('solve:') else GENERIC}


@pytest.mark.parametrize('fault', ['missing', 'wrong_frame'])
def test_incomplete_specialty(kernel_scope, run, fault):
    data = deepcopy(run[3])
    last = data['results'].pop()
    if fault == 'wrong_frame':
        data['results'].append(replace(last, frame=0))
    message = 'specialty: missing' if fault == 'missing' else 'specialty: duplicate'
    with pytest.raises(ValueError, match=message):
        scoring.merge_scores(**data)


@pytest.mark.parametrize(('fault', 'message'), [
    ('launch', 'missing chip launches'), ('runtime', 'runtime measurement mismatch'),
    ('transfer', 'accounting disagrees'),
])
def test_corrupt_measurement(kernel_scope, history_record, history, fault, message):
    sample = deepcopy(history_record['levels']['4']['frames'][1])
    if fault == 'launch':
        steps = sample['plan']['steps']
        steps[:] = [step for step in steps if step['segment'] != 'slider_advance']
    elif fault == 'runtime':
        sample['execute_seconds'].pop()
    else:
        sample['accounting']['copies']['out'] += 1
    with pytest.raises(ValueError, match=message):
        gate.check_step(sample, history['nenv'], history['segments'])


XML = '''<mujoco><worldbody>
  <body><joint type="slide" axis="1 0 0"/><geom size=".125"/></body>
  <body mocap="true"><site pos="0 .25 0"/></body>
</worldbody></mujoco>'''
MODEL = mujoco.MjModel.from_xml_string(XML)
INPUTS = ('qpos', 'qvel', 'time', 'mocap_pos', 'mocap_quat')
OUTPUTS = ('xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'xanchor', 'xaxis',
           'geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat')
ALL = INPUTS + OUTPUTS
CASES = {
    'singleton': (1, [('qpos', [0]), ('mocap_pos', [0])]),
    'exact_batch': (128, [('qpos', [127, 0, 1]), ('qvel', [1, 127])]),
    'overwrite': (259, [('qpos', [7, 128]), ('qpos', [7, 128]), ('qpos', [7])]),
    'overlap': (259, [('qpos', [9, 11, 13]), ('qpos', [13, 9, 10])]),
    'different_fields': (259, [('qpos', [88]), ('mocap_pos', [89]), ('mocap_quat', [88, 89])]),
    'boundaries': (259, [('qpos mocap_pos', [256, 127, 255, 128, 258])]),
    'tail_only': (259, [('mocap_quat qpos', [258, 256]), ('time', [257])]),
    'padding': (259, [('qpos', [258]), ('qpos', [0]), ('mocap_pos time', [0, 128])]),
    'repeated_ids': (259, [('qpos qvel', [130, 4, 130, 4, 130])]),
    'empty': (259, [('qpos mocap_pos', []), ('qvel', [])]),
    'snapshot': (259, [('qpos mocap_pos', [129, 3, 258]), ('qpos', [3, 258, 129])]),
    'instances': (259, [('qpos mocap_quat', [128, 258, 0]), ('mocap_pos qpos', [0, 128, 258])]),
}


def payload(rows, version):
    value = np.arange(rows, dtype=np.float32) / 1024 + version
    return dict(qpos=value[:, None], qvel=-value[:, None], time=value + 32,
                mocap_pos=np.stack((value + 1, -value, value + 2), axis=-1)[:, None],
                mocap_quat=np.eye(4, dtype=np.float32)[(np.arange(rows) + version) % 4, None])


def forward(state):
    data = mujoco.MjData(MODEL)
    result = {name: [] for name in OUTPUTS}
    for row in range(len(state['qpos'])):
        data.qpos[:] = state['qpos'][row]
        data.mocap_pos[:] = state['mocap_pos'][row]
        data.mocap_quat[:] = state['mocap_quat'][row]
        mujoco.mj_forward(MODEL, data)
        for name in OUTPUTS:
            field = getattr(data, name)
            if name.endswith('mat'):
                field = field.reshape(-1, 3, 3)
            result[name].append(field.copy())
    state.update({name: np.asarray(values, np.float32) for name, values in result.items()})


@cache
def resident(size, owner):
    return Sim(XML, nenv=size, device='trn')


def observe(monkeypatch, events):
    from neuron_sim.runtime import device as _device
    _, session = _device._runtime()
    runtime = type(session)

    def wrap(method, kind):
        def call(self, *args, **kwargs):
            result = method(self, *args, **kwargs)
            if kind == 'execute':
                events.append(kind)
            else:
                ref, buffer, *offset = args
                events.append((kind, id(ref), buffer.nbytes, *offset))
            return result
        return call

    for method, kind in [('tensor_write_from_pybuffer', 'in'), ('tensor_read_to_pybuffer', 'out'),
                         ('execute', 'execute')]:
        monkeypatch.setattr(runtime, method, wrap(getattr(runtime, method), kind))


class Trace:
    def __init__(self, size, owners):
        from neuron_sim.runtime import device as _device
        self.size = size
        self.sims = {owner: resident(size, owner) for owner in owners}
        self.data = {owner: sim._data for owner, sim in self.sims.items()}
        assert len({id(data) for data in self.data.values()}) == len(owners)
        for sim in self.sims.values():
            assert isinstance(sim._data, _device.DeviceData)
            sim._recorder.reset()
        self.state = {owner: {} for owner in owners}
        self.events = []
        self.steps = []
        self.snapshots = []

    def exchange(self, owner, op, ids=None, field_names=ALL, version=None, snapshot=None):
        sim = self.sims[owner]
        data = self.data[owner]
        state = self.state[owner]
        rows = range(self.size) if ids is None else ids
        refs = {(name, batch): tensor.tensor_ref for name in ALL
                for batch, tensor in enumerate(data.tensors[name])}
        before = {key: peer.accounting() for key, peer in self.sims.items()}
        expected = []
        self.events.clear()
        if op == 'run':
            launcher.set_recorder(sim._recorder)
            assert launcher.run_segment(sim._model, data, 'kinematics', device='trn') is data
            record = launcher.last_run()
            assert record['device'] == 'trn' and record['execution'] == 'chip'
            assert record['bytes_in'] == record['uploads'] == 0
            expected = ['execute'] * ((self.size + 127) // 128)
            forward(state)
        elif op == 'write':
            values = payload(len(rows), version) if snapshot is None else snapshot
            sim.write(env_ids=ids, **{name: values[name] for name in field_names})
            for name in field_names:
                field = values[name]
                stride = field.strides[0] if len(rows) else 0
                if ids is None:
                    state[name] = field.copy()
                for index, row in enumerate(rows):
                    batch, offset = divmod(row, 128)
                    tensors = data.tensors[name]
                    expected.append(('in', id(tensors[batch].tensor_ref), stride, offset * stride))
                    if row == 0 and self.size % 128:
                        tail = self.size % 128
                        expected.append(('in', id(tensors[-1].tensor_ref), (128 - tail) * stride, tail * stride))
                    state[name][row] = field[index]
                if snapshot is None:
                    field.fill(-99)
        else:
            actual = sim.read(*field_names, env_ids=ids)
            assert set(actual) == set(field_names)
            for name in field_names:
                reference_rows = state[name][list(rows)]
                np.testing.assert_array_equal(actual[name], reference_rows, strict=True, err_msg=name)
                if name in INPUTS:
                    assert actual[name].tobytes() == reference_rows.tobytes(), name
                self.snapshots.append((actual[name], actual[name].tobytes()))
                for batch in sorted({row // 128 for row in rows}):
                    ref = data.tensors[name][batch].tensor_ref
                    expected.append(('out', id(ref), state[name][0].nbytes * 128))
        assert self.events == expected
        assert sim._data is data
        assert all(data.tensors[name][batch].tensor_ref is ref for (name, batch), ref in refs.items())
        for key, peer in self.sims.items():
            if key != owner:
                assert peer.accounting() == before[key]
        previous = before[owner]
        after = sim.accounting()
        step = dict(owner=owner, op=op)
        if op != 'run':
            step.update(fields=list(field_names), env_ids=ids)
        if version is not None:
            step['version'] = version
        if snapshot is not None:
            step['source'] = 'saved qpos read before second patch'
        for direction in ('in', 'out'):
            sizes = [event[2] for event in self.events if event[0] == direction]
            copies = after['copies'][direction] - previous['copies'][direction]
            key = 'bytes_' + direction
            amount = after['totals'][key] - previous['totals'][key]
            assert (copies, amount) == (len(sizes), sum(sizes))
            step[direction] = [copies, amount]
        assert after['host_copies'] == sum(after['copies'].values())
        old = previous.get('launches', [])
        launches = after.get('launches', [])
        assert launches[:len(old)] == old
        assert after['total_segments'] == after['device_segments'] == len(launches)
        assert after['host_segments'] == 0
        added = launches[len(old):]
        assert len(added) == self.events.count('execute')
        if op == 'run':
            assert set(after['devices']) == {'trn'}
            for start, event, raw in zip(range(0, self.size, 128), added, record['launches'], strict=True):
                assert event['executed'] == raw['executed'] == 'chip'
                assert event['segment'] == event['kernel'] == raw['kernel'] == 'kinematics'
                assert event['nenv'] == raw['nenv'] == min(128, self.size - start)
                assert event['seconds'] == raw['seconds'] and np.isfinite(event['seconds'])
        step['launches'] = added
        self.steps.append(step)
        if op == 'read':
            return actual


def measure(case):
    size, operations = CASES[case]
    owners = 'AB' if case == 'instances' else 'A'
    trace = Trace(size, owners)
    exchange = trace.exchange
    with pytest.MonkeyPatch.context() as monkeypatch:
        observe(monkeypatch, trace.events)
        for index, owner in enumerate(owners):
            exchange(owner, 'write', field_names=INPUTS, version=index)
            exchange(owner, 'run')
            exchange(owner, 'read')
        for index, (names, ids) in enumerate(operations):
            owner = owners[index % len(owners)]
            exchange(owner, 'write', ids, names.split(), index + 3)
            if case in ('snapshot', 'instances'):
                exchange(owner, 'run')
                exchange(owner, 'read', ids[::-1])
            if case == 'snapshot' and index == 0:
                saved = exchange(owner, 'read', ids, ('qpos',))
        if case == 'snapshot':
            exchange('A', 'write', [4, 130, 257], ('qpos',), snapshot=saved)
        for owner in owners:
            exchange(owner, 'read', ids[::-1])
            exchange(owner, 'read')
            exchange(owner, 'run')
            exchange(owner, 'read')
        for array, original in trace.snapshots:
            assert array.tobytes() == original
    return dict(nenv=size, steps=trace.steps)


@pytest.fixture
def release_recorder():
    yield
    launcher.set_recorder(None)


MIXED_STATE_IO_XML = '''<mujoco><worldbody>
  <body><freejoint/><geom size=".125"/>
    <body pos="0 .5 0"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom size=".0625"/><site pos=".125 0 .25"/>
    </body>
  </body>
</worldbody><actuator>
  <motor joint="slide"/>
  <general joint="slide" dyntype="filter" dynprm=".25"/>
  <general joint="slide" dyntype="integrator"/>
</actuator></mujoco>'''
MIXED_STATE_IO_MODEL = mujoco.MjModel.from_xml_string(MIXED_STATE_IO_XML)
ADDRESSES = dict(jnt_qposadr=[0, 7], jnt_dofadr=[0, 6], actuator_actadr=[-1, 0, 1], actuator_actnum=[0, 1, 1])
WIDTHS = dict(qpos=8, qvel=7, act=2, ctrl=3)
MIXED_STATE_IO_CASES = {
    'singleton': (1, [0], [0], [0], [0]),
    'full_tile': (128, [127, 1, 0], [2, 127], [1, 2], [2, 0, 3, 127, 1]),
    'disjoint': (259, [0, 128], [127, 256], [258, 255], [255, 0, 258, 128, 257, 256, 127]),
    'overlap': (259, [258, 128, 0, 5], [128, 5, 6, 7], [7, 258, 8, 5], [8, 6, 0, 5, 9, 7, 128, 258]),
    'seams': (259, [256, 127, 255, 128], [0, 256, 128], [255, 127, 258], [127, 128, 0, 258, 255, 254, 256]),
    'tail': (259, [258, 256], [257, 258], [256, 257], [257, 256, 258]),
    'repeated': (259, [128, 0, 128], [258, 258, 1], [0, 1, 0], [258, 128, 0, 128, 1, 258]),
}


def payload_mixed_state_io(count, version):
    index = np.arange(count)
    value = version + index.astype(np.float32) / 512
    quat = np.eye(4, dtype=np.float32)[(index + version) % 4]
    return dict(qpos=np.column_stack((value, -value, value + 1, quat, value / 8)),
                qvel=-value[:, None] - np.arange(7, dtype=np.float32) - 8,
                act=np.column_stack((value + 16, 32 - value)),
                ctrl=value[:, None] + np.arange(3, dtype=np.float32) + 64, time=value + 128)


def forward_mixed_state_io(qpos):
    data = mujoco.MjData(MIXED_STATE_IO_MODEL)
    result = {name: [] for name in OUTPUTS}
    for row in qpos:
        data.qpos[:] = row
        mujoco.mj_forward(MIXED_STATE_IO_MODEL, data)
        for name, values in result.items():
            field = getattr(data, name)
            values.append((field.reshape(-1, 3, 3) if name.endswith('mat') else field).copy())
    return {name: np.stack(values) for name, values in result.items()}


@cache
def resident_mixed_state_io(size):
    return Sim(MIXED_STATE_IO_XML, nenv=size, device='trn')


def measure_mixed_state_io(case):
    from neuron_sim.runtime import device as _device
    size, positions, velocities, activations, selection = MIXED_STATE_IO_CASES[case]
    sim = resident_mixed_state_io(size)
    data = sim._data
    assert isinstance(data, _device.DeviceData)
    for model in (MIXED_STATE_IO_MODEL, sim._model):
        assert (model.nq, model.nv, model.na, model.nu) == tuple(WIDTHS.values())
        for name, addresses in ADDRESSES.items():
            np.testing.assert_array_equal(getattr(model, name), addresses, err_msg=name)
    state = payload_mixed_state_io(size, 0)
    sim.write(**state)
    sim._recorder.reset()
    events, runs, patches, snapshots = [], [], [], []
    batches = list(range(0, size, 128))

    def ref(name, batch):
        return id(data.tensors[name][batch].tensor_ref)

    def run():
        events.clear()
        assert launcher.run_segment(sim._model, data, 'kinematics', device='trn') is data
        record = launcher.last_run()
        assert record['execution'] == 'chip' and record['device'] == 'trn'
        assert record['uploads'] == record['bytes_in'] == 0
        assert events == ['execute'] * len(batches)
        seconds = []
        for start, launch in zip(batches, record['launches'], strict=True):
            assert launch['executed'] == 'chip' and launch['kernel'] == 'kinematics'
            assert launch['nenv'] == min(128, size - start)
            seconds.append(launch['seconds'])
        runs.append(dict(after_patch=len(patches), seconds=seconds))
        return forward_mixed_state_io(state['qpos'])

    def read(ids, field_names, unchanged=None):
        events.clear()
        actual = sim.read(*field_names, env_ids=ids)
        assert set(actual) == set(field_names)
        rows = slice(None) if ids is None else ids
        expected = state | derived
        touched = range(len(batches)) if ids is None else sorted({row // 128 for row in ids})
        assert events == [('out', ref(name, batch), 128 * expected[name][0].size * 4)
                          for name in field_names for batch in touched]
        for name in field_names:
            if name in state:
                want = state[name][rows]
                np.testing.assert_array_equal(actual[name], want, strict=True, err_msg=name)
                assert actual[name].tobytes() == want.tobytes(), name
        if 'xpos' in field_names:
            testing.assert_fields(actual, {name: derived[name][rows] for name in OUTPUTS},
                                  'kinematics', dtype=np.float32)
            if unchanged is not None:
                for name in OUTPUTS:
                    assert actual[name].tobytes() == unchanged[name], name
        if ids is not None:
            snapshots.extend((field, field.tobytes()) for field in actual.values())
        else:
            return {name: actual[name].tobytes() for name in OUTPUTS}

    operations = [('qpos', positions), ('qvel', velocities), ('act', activations),
                  ('qvel', velocities[::-1]), ('qpos', positions[::-1]), ('act', activations[::-1])]
    all_fields = tuple(state) + OUTPUTS
    with pytest.MonkeyPatch.context() as monkeypatch:
        observe(monkeypatch, events)
        launcher.set_recorder(sim._recorder)
        derived = run()
        previous = read(None, all_fields)
        for version, (name, ids) in enumerate(operations, 1):
            values = payload_mixed_state_io(len(ids), version)[name]
            stride = WIDTHS[name] * 4
            expected = []
            for index, row in enumerate(ids):
                batch, offset = divmod(row, 128)
                expected.append(('in', ref(name, batch), stride, offset * stride))
                if row == 0 and (tail := size % 128):
                    expected.append(('in', ref(name, -1), (128 - tail) * stride, tail * stride))
                state[name][row] = values[index]
            events.clear()
            sim.write(env_ids=ids, **{name: values})
            assert events == expected
            values.fill(-999)
            order = selection if version % 2 else selection[::-1]
            patches.append(dict(version=version, field=name, write=ids, read=order,
                                bytes_in=sum(event[2] for event in events)))
            read(order, (name,))
            read(None, all_fields, previous)
            if name == 'qpos' or version == len(operations):
                derived = run()
                read(order, all_fields)
                previous = read(None, all_fields)
        for field, original in snapshots:
            assert field.tobytes() == original
    accounting = sim.accounting()
    assert accounting['device_segments'] == accounting['total_segments'] == len(runs) * len(batches)
    assert accounting['totals']['bytes_in'] == sum(step['bytes_in'] for step in patches)
    record = launcher.last_run()
    return dict(nenv=size, patches=patches, runs=runs, bytes_out=accounting['totals']['bytes_out'],
                sbuf_peak=record['sbuf_peak'], instructions=record['launches'][0]['instructions'])


TRANSFER_BOUNDARY_XML = '''<mujoco><worldbody><body pos=".5 0 0">
  <joint type="slide" axis="1 0 0"/><geom size=".125"/>
</body></worldbody></mujoco>'''
NENV = 131
ROWS = 128
TRANSFER_BOUNDARY_OUTPUTS = sorted('xpos xquat xmat xipos ximat xanchor xaxis geom_xpos geom_xmat'.split())
LAUNCHES = [['execute', batch, ['qpos'], TRANSFER_BOUNDARY_OUTPUTS] for batch in range(2)]


class Boundary:
    """Observe completed NRT calls, including those below NrtpyTensor helpers."""

    def __init__(self, monkeypatch):
        from neuron_sim.runtime import device as _device
        _, session = _device._runtime()
        runtime = type(session)
        self.pending = []
        self.slots = {}
        allocate = runtime.allocate_tensor
        execute = runtime.execute
        read = runtime.tensor_read
        read_buffer = runtime.tensor_read_to_pybuffer
        write = runtime.tensor_write
        write_buffer = runtime.tensor_write_from_pybuffer

        def allocation(owner, size, core_id=0, name=None, dtype=None):
            ref = allocate(owner, size, core_id, name, dtype)
            self.pending.append(('alloc', ref, 0, size))
            assert core_id == 0
            return ref

        def launch(owner, model, inputs, outputs, *args, **kwargs):
            result = execute(owner, model, inputs, outputs, *args, **kwargs)
            self.pending.append(('execute', tuple(inputs.values()), tuple(outputs.values())))
            return result

        def download(owner, tensor, offset=0, size=0):
            result = read(owner, tensor, offset, size)
            self.pending.append(('out', tensor, offset, len(result)))
            return result

        def download_buffer(owner, tensor, buffer, offset=0, size=0):
            result = read_buffer(owner, tensor, buffer, offset, size)
            self.pending.append(('out', tensor, offset, size or memoryview(buffer).nbytes))
            return result

        def upload(owner, tensor, data, offset=0):
            result = write(owner, tensor, data, offset)
            self.pending.append(('in', tensor, offset, len(data)))
            return result

        def upload_buffer(owner, tensor, buffer, offset=0):
            result = write_buffer(owner, tensor, buffer, offset)
            self.pending.append(('in', tensor, offset, memoryview(buffer).nbytes))
            return result

        monkeypatch.setattr(runtime, 'allocate_tensor', allocation)
        monkeypatch.setattr(runtime, 'execute', launch)
        monkeypatch.setattr(runtime, 'tensor_read', download)
        monkeypatch.setattr(runtime, 'tensor_read_to_pybuffer', download_buffer)
        monkeypatch.setattr(runtime, 'tensor_write', upload)
        monkeypatch.setattr(runtime, 'tensor_write_from_pybuffer', upload_buffer)

    def bind(self, data):
        for name, tensors in data.tensors.items():
            for batch, tensor in enumerate(tensors):
                if tensor is not None:
                    ref = tensor.tensor_ref
                    assert id(ref) not in self.slots
                    self.slots[id(ref)] = (name, batch, ref)

    def finish(self, window, data):
        def slot(ref):
            assert id(ref) in self.slots, (window, 'unbound tensor', ref)
            name, batch, original = self.slots[id(ref)]
            assert data.tensors[name][batch].tensor_ref is original
            return name, batch

        events = []
        for kind, *args in self.pending:
            if kind == 'execute':
                inputs, outputs = [[slot(ref) for ref in group] for group in args]
                batch, = {index for _, index in inputs + outputs}
                events.append([kind, batch, sorted(name for name, _ in inputs), sorted(name for name, _ in outputs)])
                continue
            ref, offset, size = args
            name, batch = slot(ref)
            stride = 4 * prod(data.fields[name][0])
            assert offset % stride == size % stride == 0 and 0 < size <= ROWS * stride - offset
            start = batch * ROWS + offset // stride
            end = start + size // stride
            events.append([kind, name, batch, offset, size, min(start, data.nenv), min(end, data.nenv)])
        assert all(data.tensors[name][batch].tensor_ref is ref for name, batch, ref in self.slots.values()), window
        self.pending.clear()
        return events


def check(window, events, expected):
    assert events == expected, f'{window}: unexpected NRT boundary: {events} != {expected}'


def measure_transfer_boundary():
    from neuron_sim.runtime import device as _device
    windows = {}
    state = np.zeros((NENV, 1), np.float32)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(launcher, '_recorder', launcher._recorder)
        monkeypatch.setattr(launcher, '_last_run', launcher._last_run)
        trace = Boundary(monkeypatch)
        sim = Sim(TRANSFER_BOUNDARY_XML, nenv=NENV, device='trn')
        data = sim._data
        assert isinstance(data, _device.DeviceData)
        trace.bind(data)

        def finish(window, expected, **details):
            events = trace.finish(window, data)
            check(window, events, expected)
            windows[window] = dict(events=events, **details)

        initial_events = []
        for name, (shape, _) in data.fields.items():
            if not prod(shape) or name in data.initial:
                continue
            for batch, start in enumerate(range(0, NENV, ROWS)):
                for kind in ('alloc', 'in'):
                    initial_events.append([kind, name, batch, 0, ROWS * prod(shape) * 4, start, min(start + ROWS, NENV)])
        finish('init', initial_events)

        def compute(window):
            assert launcher.run_segment(sim._model, data, 'kinematics', device='trn') is data
            record = launcher.last_run()
            assert record['device'] == 'trn' and record['execution'] == 'chip'
            assert record['uploads'] == record['bytes_in'] == 0
            batches = [item['nenv'] for item in record['launches']]
            assert batches == [128, 3]
            finish(window, LAUNCHES, valid_rows=batches,
                   sbuf_bytes=[item['sbuf_allocated'] for item in _device.last_allocations()])

        def write(window, ids, values):
            rows = np.array(values, np.float32)[:, None]
            sim.write(env_ids=ids, qpos=rows)
            expected = []
            for row, value in zip(ids, rows, strict=True):
                state[row] = value
                expected.append(['in', 'qpos', row // ROWS, row % ROWS * 4, 4, row, row + 1])
                if row == 0:
                    tail = NENV % ROWS
                    expected.append(['in', 'qpos', NENV // ROWS, tail * 4, (ROWS - tail) * 4, NENV, NENV])
            finish(window, expected, env_ids=ids, qpos=values)

        def read(window, ids):
            actual = sim.read('qpos', 'xpos', env_ids=ids)
            expected = []
            for name, stride in [('qpos', 4), ('xpos', 24)]:
                for batch in sorted({row // ROWS for row in ids}):
                    start = batch * ROWS
                    expected.append(['out', name, batch, 0, stride * ROWS, start, min(start + ROWS, NENV)])
            finish(window, expected, env_ids=ids, qpos=actual['qpos'].tolist(), xpos=actual['xpos'].tolist())
            positions = np.zeros((len(ids), 2, 3), np.float32)
            positions[:, 1, 0] = .5 + state[ids, 0]
            np.testing.assert_array_equal(actual['qpos'], state[ids], strict=True)
            np.testing.assert_array_equal(actual['xpos'], positions, strict=True)

        compute('warmup')
        write('write', [130, 0, 127, 128], [-2.5, .25, 3.5, -.75])
        compute('compute_1')
        compute('compute_2')
        read('tail', [130, 129, 130])
        read('partial', [128, 0, 127, 126])
        write('overwrite', [128, 127], [1.25, -4.5])
        compute('recompute')
        read('verify', [127, 128, 129, 130, 0, 126])
        read('empty', [])

        _, session = _device._runtime()
        ref = data.tensors['qpos'][0].tensor_ref
        assert launcher.run_segment(sim._model, data, 'kinematics', device='trn') is data
        session.tensor_read(ref, 4, 4)
        extra = trace.finish('extra_read', data)
        session.tensor_write(ref, state[127].tobytes(), 508)
        session.tensor_write(ref, state[127].tobytes(), 508)
        duplicate = trace.finish('duplicate', data)
        sim.write(env_ids=[127], qvel=state[[127]])
        misplaced = trace.finish('wrong_field', data)
    return dict(target='trn2', core=0, segment='kinematics', model=TRANSFER_BOUNDARY_XML, nenv=NENV, dtype='float32',
                transfer='[alloc/in/out, field, batch, byte_offset, physical_bytes, valid_env_begin, valid_env_end]',
                ranges='Global half-open rows; empty interval denotes padding. env_ids are public selections.',
                launch='[execute, batch, input_fields, output_fields]', windows=windows,
                negative=dict(extra_read=extra, duplicate=duplicate, wrong_field=misplaced))


@pytest.fixture(scope='module')
def transfer_trace():
    return measure_transfer_boundary()


def test_initial_uploads(transfer_trace):
    events = transfer_trace['windows']['init']['events']
    assert events[::2] and all(event[0] == 'alloc' for event in events[::2])
    assert events[1::2] == [['in', *event[1:]] for event in events[::2]]


@pytest.mark.parametrize('window', ['warmup', 'compute_1', 'compute_2', 'recompute'])
def test_resident_launch(transfer_trace, window):
    run = transfer_trace['windows'][window]
    assert [event[:2] for event in run['events']] == [['execute', 0], ['execute', 1]]
    assert all(0 < size <= 212984 for size in run['sbuf_bytes'])


def test_padding_is_not_state(transfer_trace):
    events = transfer_trace['windows']['write']['events']
    assert sum(event[4] for event in events) == 516
    assert sum(event[6] - event[5] for event in events) == 4


@pytest.mark.parametrize(('window', 'total'), [('tail', 3584), ('partial', 7168), ('verify', 7168), ('empty', 0)])
def test_selected_batches(transfer_trace, window, total):
    assert sum(event[4] for event in transfer_trace['windows'][window]['events']) == total


def test_overwrite_is_visible(transfer_trace):
    def by_id(window):
        sample = transfer_trace['windows'][window]
        return dict(zip(sample['env_ids'], sample['xpos'], strict=True))

    before = by_id('partial')
    after = by_id('verify')
    assert {row for row in before if before[row] != after[row]} == {127, 128}


@pytest.mark.parametrize(('fault', 'allowed', 'observed'), [
    ('extra_read', LAUNCHES, [*LAUNCHES, ['out', 'qpos', 0, 4, 4, 1, 2]]),
    ('duplicate', [['in', 'qpos', 0, 508, 4, 127, 128]], [['in', 'qpos', 0, 508, 4, 127, 128]] * 2),
    ('wrong_field', [['in', 'qpos', 0, 508, 4, 127, 128]], [['in', 'qvel', 0, 508, 4, 127, 128]]),
])
def test_reject_real_fault(transfer_trace, fault, allowed, observed):
    events = transfer_trace['negative'][fault]
    assert events == observed
    with pytest.raises(AssertionError, match='unexpected NRT boundary'):
        check(fault, events, allowed)


SPARSE_STATE_XML = '''<mujoco><worldbody>
  <body><joint type="hinge" axis="0 0 1"/><geom size=".1" mass="1" pos=".25 0 0"/>
    <body pos=".5 0 0"><joint type="slide" axis="1 0 0"/>
      <geom size=".08" mass="1"/><site pos=".125 .25 0"/>
    </body>
  </body>
</worldbody></mujoco>'''
SPARSE_STATE_MODEL = mujoco.MjModel.from_xml_string(SPARSE_STATE_XML)
SIZE = 259
SPARSE_STATE_OUTPUTS = {'kinematics': ('xpos', 'site_xpos'), 'com_pos': ('subtree_com', 'cdof'),
                        'com_vel': ('cvel', 'cdof_dot'), 'subtree_vel': ('subtree_linvel', 'subtree_angmom')}
FIELDS = sum(SPARSE_STATE_OUTPUTS.values(), ())
SPARSE_STATE_CASES = {'last': [127], 'first': [128], 'seam': [128, 127], 'scattered': [256, 7, 193, 258, 127, 128, 41]}
MODES = [('qpos',), ('qvel',), ('qpos', 'qvel')]


def initial():
    row = np.arange(SIZE, dtype=np.float32) / 512
    return dict(qpos=np.column_stack((row, row / 4)), qvel=np.column_stack((1 + row, -row)))


def updated(ids, field_names):
    state = initial()
    for name in field_names:
        state[name][ids] += [-.75, .25] if name == 'qpos' else [-2., .5]
    return state


def reference(state):
    data = mujoco.MjData(SPARSE_STATE_MODEL)
    result = {name: [] for name in FIELDS}
    for pos, vel in zip(state['qpos'], state['qvel'], strict=True):
        data.qpos[:] = pos
        data.qvel[:] = vel
        mujoco.mj_forward(SPARSE_STATE_MODEL, data)
        mujoco.mj_subtreeVel(SPARSE_STATE_MODEL, data)
        for name in FIELDS:
            result[name].append(getattr(data, name).copy())
    return {name: np.stack(rows) for name, rows in result.items()}


def check_sparse_state(actual, expected):
    for segment, names in SPARSE_STATE_OUTPUTS.items():
        testing.assert_fields(actual, {name: expected[name] for name in names}, segment, dtype=np.float32)


@cache
def resident_sparse_state(owner):
    return Sim(SPARSE_STATE_XML, nenv=SIZE, device='trn')


def run_sparse_state(sim, events, resources=None):
    from neuron_sim.runtime import device as _device
    data = sim._data
    assert isinstance(data, _device.DeviceData)
    launcher.set_recorder(sim._recorder)
    batches = [min(128, SIZE - start) for start in range(0, SIZE, 128)]
    for segment in SPARSE_STATE_OUTPUTS:
        events.clear()
        assert launcher.run_segment(sim._model, data, segment, device='trn') is data
        record = launcher.last_run()
        assert record['execution'] == 'chip' and record['device'] == 'trn'
        assert record['uploads'] == record['bytes_in'] == 0
        assert events == ['execute'] * len(batches)
        assert [(item['executed'], item['kernel'], item['nenv']) for item in record['launches']] == [
            ('chip', segment, count) for count in batches]
        if resources is not None:
            allocation = _device.last_allocations()[0]
            resources[segment] = dict(instructions_per_batch=record['launches'][0]['instructions'],
                                      sbuf_peak=record['sbuf_peak'], sbuf_allocated=allocation['sbuf_allocated'])
    return read_outputs(sim, events)


def read_outputs(sim, events, ids=None):
    events.clear()
    actual = sim.read(*FIELDS, env_ids=ids)
    batches = sorted({row // 128 for row in (range(SIZE) if ids is None else ids)})
    assert events == [('out', id(sim._data.tensors[name][batch].tensor_ref), 128 * actual[name][0].nbytes)
                      for name in FIELDS for batch in batches]
    return actual


def patch_rows(sim, events, target, field_names, rows):
    events.clear()
    sim.write(env_ids=rows, **{name: target[name][rows] for name in field_names})
    expected = []
    for name in field_names:
        stride = target[name][0].nbytes
        for row in rows:
            batch, offset = divmod(row, 128)
            tensor = sim._data.tensors[name][batch]
            expected.append(('in', id(tensor.tensor_ref), stride, offset * stride))
    assert events == expected
    return sum(event[2] for event in events)


def measure_sparse_state(case, field_names, resources=None):
    ids = SPARSE_STATE_CASES[case]
    target = updated(ids, field_names)
    baseline, split, merged = (resident_sparse_state(owner) for owner in ('full', 'split', 'merged'))
    assert len({id(sim._data) for sim in (baseline, split, merged)}) == 3
    events = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        observe(monkeypatch, events)
        start = initial()
        baseline.write(**start)
        before = run_sparse_state(baseline, events, resources)
        check_sparse_state(before, reference(start))
        for sim in (split, merged):
            sim.write(**start)
            compare(run_sparse_state(sim, events), before)
        baseline.write(**target)
        full = run_sparse_state(baseline, events)
        expected = reference(target)
        check_sparse_state(full, expected)
        untouched = np.setdiff1d(np.arange(SIZE), ids)
        compare(full, before, untouched)
        written = 0
        for index, row in enumerate(ids, 1):
            for field in field_names:
                written += patch_rows(split, events, target, [field], [row])
                if field != field_names[-1]:
                    intermediate = {name: values[row:row + 1] for name, values in start.items()}
                    intermediate[field] = target[field][row:row + 1]
                    current = run_sparse_state(split, events)
                    check_sparse_state({name: values[row:row + 1] for name, values in current.items()},
                                       reference(intermediate))
                    compare(current, full, ids[:index - 1])
                    compare(current, before, np.setdiff1d(np.arange(SIZE), ids[:index]))
            partial = run_sparse_state(split, events)
            compare(partial, full, ids[:index])
            compare(partial, before, np.setdiff1d(np.arange(SIZE), ids[:index]))
        assert patch_rows(merged, events, target, field_names, ids) == written
        combined = run_sparse_state(merged, events)
        for actual in (partial, combined):
            check_sparse_state(actual, expected)
            compare(actual, full)
        read_bytes = sum(event[2] for event in events)
        neighbors = sorted({row + step for row in ids for step in (-1, 1) if row + step in untouched})
        selection = ids + neighbors
        for sim in (split, merged):
            compare(sim.read(*target), target)
            compare(read_outputs(sim, events, selection), {name: full[name][selection] for name in FIELDS})
        witnesses = [name for field, name in [('qpos', 'site_xpos'), ('qvel', 'subtree_linvel')] if field in field_names]
        delta = {name: np.max(np.abs(combined[name][ids] - before[name][ids]), axis=(1, 2)) for name in witnesses}
        assert all(np.all(values > 0) for values in delta.values())
        return dict(ids=ids, unchanged_neighbors=neighbors, fields=list(field_names), patch_bytes_per_path=written,
                    output_bytes_per_run=read_bytes, selected_read_bytes=sum(event[2] for event in events),
                    max_abs_change_by_id={name: values.tolist() for name, values in delta.items()})


def compare(actual, expected, rows=slice(None)):
    for name in expected:
        np.testing.assert_array_equal(actual[name][rows], expected[name][rows], strict=True, err_msg=name)


@pytest.mark.parametrize('fault', ['shift', 'omit_second', 'stale'])
def test_reject_sparse_fault(fault, monkeypatch):
    sim = resident_sparse_state('split')
    events = []
    observe(monkeypatch, events)
    sim.write(**initial())
    run_sparse_state(sim, events)
    ids = [127, 128, 193]
    target = updated(ids, ('qvel',))
    rows = [row + 1 for row in ids] if fault == 'shift' else ids
    if fault == 'omit_second':
        rows = ids[:1]
    values = initial() if fault == 'stale' else target
    sim.write(env_ids=rows, qvel=values['qvel'][ids[:len(rows)]])
    actual = run_sparse_state(sim, events)
    expected = reference(target)
    with pytest.raises(AssertionError, match='subtree_linvel:'):
        testing.assert_fields(actual, {'subtree_linvel': expected['subtree_linvel']}, 'subtree_vel', dtype=np.float32)


BOUNDS = metrics.Tolerances.load().for_model('*')
KINDS = ('fixed', 'sphere')
TENDON_LEVELS = (3, 4)


def compare_tendon(segment, name, got, want, level, enforce=True):
    field = 'qacc' if segment == 'forward' and name == 'qacc_warmstart' else name
    floor, limit = BOUNDS.lookup(segment, field, level)
    dtype = np.float64 if level == 'float64' else np.float32
    result = metrics.check_array(name, got, want.astype(float), floor, limit, dtype)
    assert np.isfinite(result.err) and (result.ok or not enforce), (segment, name, result.line())
    return float(result.err / limit)


def check_path(kind, actual, expected, level):
    count = 4 if kind == 'sphere' else 0
    np.testing.assert_array_equal(actual['ten_wrapnum'], count)
    for name in ('ten_wrapnum', 'ten_wrapadr'):
        np.testing.assert_array_equal(actual[name], expected[name])
    if not count:
        return {}
    np.testing.assert_array_equal(actual['ten_wrapadr'], 0)
    objects = actual['wrap_obj'].reshape(seq.NENV, -1)[:, :count]
    np.testing.assert_array_equal(objects, expected['wrap_obj'].reshape(seq.NENV, -1)[:, :count])
    points = [values['wrap_xpos'].reshape(seq.NENV, -1, 3)[:, :count] for values in (actual, expected)]
    return {'wrap_xpos': compare_tendon('tendon', 'wrap_xpos', *points, level)}


def check_frame(kind, actual, expected, level):
    ratios = check_path(kind, actual, expected, level)
    for stage in seq.STAGES:
        for name in stage.BINDING.writes:
            if name not in seq.OUTPUTS or name in seq.PATH_WRITES:
                continue
            segment = stage.BINDING.segment
            if level != 'chip' and name in seq.FORCES:
                segment = 'forward'
            ratios[name] = compare_tendon(segment, name, actual[name], expected[name], level)
    if level != 'chip':
        ratios['qacc'] = compare_tendon('forward', 'qacc', actual['qacc'], expected['qacc'], level)
    np.testing.assert_array_equal(actual['qacc'], actual['qacc_smooth'])
    np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    return ratios


def replay(model, inputs):
    data = loader.make_data(model, seq.NENV, np.float32).replace(**inputs)
    expected = {}
    for stage in seq.STAGES:
        local = stage.run(model, data)
        expected.update({name: getattr(local, name) for name in stage.BINDING.writes})
    return expected


def check_sample(sample):
    gate.check_step(sample, seq.NENV, seq.REQUIRED)
    launches = [event['kernel'] for event in sample['accounting']['launches']]
    assert tuple(name for name in launches if name in seq.REQUIRED) == seq.REQUIRED


def run_tendon(kind, case, sim):
    sim.reset()
    sim.write(**case['inputs'])
    model = loader.put_model(case['source']).cast(np.float32)
    previous = case['inputs'] | sim.read('time', 'qacc_warmstart')
    independent = previous
    original = seq.source(kind)
    samples, frames = [], []
    for drive in case['frames']:
        sim.write(**drive)
        entry = sim.read(*seq.STATE, 'ctrl')
        for name, value in (previous | drive).items():
            assert entry[name].tobytes() == value.tobytes(), name
        sample = gate.measure(sim, seq.NENV, seq.REQUIRED)
        check_sample(sample)
        actual = sim.read(*seq.READS)
        inputs = actual | entry
        expected = seq.advance(case['source'], entry, inputs)
        independent = seq.advance(original, independent | drive)
        sample['replay'] = check_frame(kind, actual, expected, 'float32')
        sample['chip'] = check_frame(kind, actual, replay(model, inputs), 'chip')
        sample['independent'] = {
            name: compare_tendon('step' if name in ('qpos', 'qvel', 'time') else 'forward', name,
                                 actual[name], independent[name], 'float32', enforce=False)
            for name in (*seq.STATE, *seq.FORCES)}
        sample['entry_sha256'] = {name: gate.digest(value) for name, value in entry.items()}
        sample['ctrl'] = drive['ctrl'].tolist()
        sample['outputs'] = {name: actual[name].tolist() for name in seq.OUTPUTS}
        samples.append(sample)
        frames.append((entry, actual, expected))
        previous = {name: actual[name] for name in seq.STATE}
    return samples, frames


def validate(kind, samples):
    case = seq.case(kind)
    previous = case['inputs'] | dict(time=np.zeros(seq.NENV, np.float32),
                                      qacc_warmstart=np.zeros_like(case['inputs']['qvel']))
    for sample, drive in zip(samples, case['frames'], strict=True):
        check_sample(sample)
        entry = previous | drive
        assert sample['entry_sha256'] == {name: gate.digest(value) for name, value in entry.items()}
        assert sample['ctrl'] == drive['ctrl'].tolist()
        output = {name: np.asarray(values, np.int32 if name in ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj')
                                   else np.float32) for name, values in sample['outputs'].items()}
        check_frame(kind, output, seq.advance(case['source'], entry), 'float32')
        for key in ('replay', 'chip'):
            assert sample[key] and all(0 <= ratio <= 1 for ratio in sample[key].values())
        previous = {name: output[name] for name in seq.STATE}
    for name in ('ten_length', 'ten_velocity', 'actuator_length', 'qfrc_actuator', 'qvel') + (
            ('ten_J', 'actuator_moment', 'wrap_xpos') if kind == 'sphere' else ()):
        values = np.array([sample['outputs'][name] for sample in samples])
        assert np.any(np.diff(values, axis=0) != 0, axis=tuple(range(1, values.ndim))).all(), name


def collect(folder):
    reports = {level: dict(level=level, nenv=seq.NENV, cases={}) for level in TENDON_LEVELS}
    results = {}
    for kind in KINDS:
        case = seq.case(kind)
        sim, allocations = gate.warm_up(case)
        for level in TENDON_LEVELS:
            samples, results[level, kind] = run_tendon(kind, case, sim)
            validate(kind, samples)
            reports[level]['cases'][kind] = dict(warmup=allocations, samples=samples)
    for level, report in reports.items():
        (folder / f'tendon_l{level}.json').write_text(json.dumps(report, allow_nan=False) + '\n')
    return results


@pytest.fixture(scope='module')
def measured(tmp_path_factory):
    return collect(tmp_path_factory.mktemp('tendon'))


@pytest.mark.parametrize('kind', KINDS)
def test_float64(kind):
    case = seq.case(kind)
    source = seq.source(kind)
    sim = Sim(source, nenv=seq.NENV, dtype=np.float64)
    sim.write(**{name: value.astype(float) for name, value in case['inputs'].items()})
    for drive in case['frames']:
        sim.write(ctrl=drive['ctrl'].astype(float))
        entry = sim.read(*seq.STATE, 'ctrl')
        sim.step()
        check_frame(kind, sim.read(*seq.OUTPUTS), seq.advance(source, entry), 'float64')


@pytest.mark.parametrize('kind', KINDS)
def test_stale_consumer(measured, kind):
    first, second = measured[3, kind][:2]
    old = first[1]
    entry, actual, expected = second
    model = loader.put_model(seq.case(kind)['source']).cast(np.float32)
    data = loader.make_data(model, seq.NENV, np.float32).replace(**(actual | entry))
    stale = data.replace(ten_length=old['ten_length'], ten_J=old['ten_J'])
    for stage in (seq.transmission, seq.velocity, seq.actuation):
        stale = stage.run(model, stale)
    for name in ('ten_length', 'actuator_length', 'qfrc_actuator'):
        with pytest.raises(AssertionError, match=name):
            check_frame(kind, actual | {name: getattr(stale, name)}, expected, 'float32')


def test_missing_wrap_consumer(measured):
    entry, actual, expected = measured[4, 'sphere'][1]
    chord = seq.advance(seq.source('chord'), entry)
    np.testing.assert_array_equal(chord['ten_wrapnum'], 2)
    for name in ('actuator_moment', 'qfrc_actuator', 'qvel'):
        with pytest.raises(AssertionError, match=name):
            check_frame('sphere', actual | {name: chord[name].astype(np.float32)}, expected, 'float32')


def validate_sensors(report, level):
    assert report['level'] == level and report['device'] == 'trn'
    assert report['nenv'] == sequence.NENV and min(report['warmup_allocations'].values()) > 0
    assert tuple(report['segments']) == sequence.REQUIRED
    frames = report['frames']
    assert len(frames) == sequence.FRAMES
    for index, frame in enumerate(frames):
        assert frame['frame'] == index
        check_step(frame, sequence.NENV, sequence.REQUIRED)
        names = [step['segment'] for step in frame['plan']['steps']]
        assert tuple(name for name in names if name in sequence.REQUIRED) == sequence.REQUIRED
        for name, value in sequence.drive(index).items():
            assert frame['entry_sha256'][name] == digest(value)
        for name in sequence.STATE:
            if index:
                assert frame['entry_sha256'][name] == frames[index - 1]['actual_sha256'][name]
        readings = np.array(frame['sensordata'], np.float32)
        assert digest(readings) == frame['actual_sha256']['sensordata']
        assert frame['contacts']['count'] == np.sum(readings[:, 4])
        assert 'contact_set' in frame['contacts']['fields']
        assert set(frame['ratios']) == set(sequence.STATE) | sequence.CHANNELS.keys()
        assert all(0 <= ratio <= 1 for ratio in frame['ratios'].values())


def response(frames, name, dtype):
    table = sequence.tolerances()
    readings = np.array([frame['sensordata'] for frame in frames], dtype)
    for frame, values in zip(frames, readings, strict=True):
        sequence.check_sensor(table, name, values, np.array(frame['reference']))
    values = readings[:, :, sequence.CHANNELS[name]]
    assert np.all(np.any(np.diff(values, axis=0) != 0, axis=(1, 2)))
    if name == 'pad':
        found = values[:, :, 0]
        assert np.any(np.diff(found, axis=0) > 0) and np.any(np.diff(found, axis=0) < 0)
        assert np.any(values[:, :, 1] > 0) and np.any((found == 1) & (values[:, :, 1] == 0))
        np.testing.assert_array_equal(values[:, :, 4][found == 1], readings[:, :, 0][found == 1])
    else:
        assert np.all(np.any(values != 0, axis=(0, 1)))
        assert np.any(np.ptp(values, axis=1) > 0)


def test_resident_steps(tmp_path):
    paths = list(sequence.archive(tmp_path))
    for path, level in zip(paths, ('3', '4'), strict=True):
        report = json.loads(path.read_text())
        validate_sensors(report, level)
        for name in sequence.CHANNELS:
            response(report['frames'], name, np.float32)


def test_float64_and_site_axes():
    frames = sequence.reference_run()['frames']
    for name in sequence.CHANNELS:
        response(frames, name, np.float64)
    model = sequence.scene(np.float64)
    rotation = model.site_quat[0]
    np.testing.assert_array_equal(rotation, [.5, .5, -.5, .5])
    for index, frame in enumerate(frames):
        loads = sequence.drive(index)
        wrench = loads['xfrc_applied'][:, 1].astype(float)
        force = np.column_stack((-wrench[:, :2], loads['qfrc_applied']))
        moment = np.cross(-model.site_pos[0], force) - wrench[:, 3:]
        for name, world in [('load', force), ('moment', moment)]:
            local = world[:, [2, 0, 1]] * [1, -1, -1]
            actual = np.asarray(frame['sensordata'])[:, sequence.CHANNELS[name]]
            sequence.checked(sequence.tolerances(), 'sensor_acc_frame', 'sensordata', actual, local)


@pytest.fixture(scope='module')
def device():
    try:
        yield sequence_batch_views.prepare()
    finally:
        launcher.set_recorder(None)


@pytest.fixture(scope='module', params=['3', '4'])
def transaction(device, request, tmp_path_factory):
    result = sequence_batch_views.run(*device, request.param)
    path = tmp_path_factory.mktemp('batch_views') / f'batch_views_l{request.param}.json'
    path.write_text(json.dumps(result[0], allow_nan=False))
    return result


def test_float64_c():
    try:
        sim = Sim(sequence_batch_views.MJCF, sequence_batch_views.NENV, device='reference', dtype=np.float64)
        report, _, _ = sequence_batch_views.run(sim, [], 'float64')
        assert len(report['resident_steps']) == 3
    finally:
        launcher.set_recorder(None)


@pytest.mark.parametrize('fault', ['empty', 'swap', 'stale', 'geometry', 'position', 'valid'])
def test_reject_corruption(transaction, fault):
    _, model, retained = transaction
    snapshot, original, state, reference_values = retained[-1]
    wrong = {name: value.copy() for name, value in original.items()}
    match fault:
        case 'empty':
            wrong = snapshot.read(**(sequence_batch_views.SELECT | {'slot_ids': ()}))
        case 'swap':
            wrong['contact_pos'][[0, 2]] = wrong['contact_pos'][[2, 0]]
        case 'stale':
            wrong = retained[0][0].read(**sequence_batch_views.SELECT)
        case 'geometry':
            wrong['contact_geom'][0, 1] = wrong['contact_geom'][0, 0]
        case 'position':
            wrong['contact_pos'][0, 1, 0] += 1
        case 'valid':
            wrong['contact_valid'][0, 1] = False
    with pytest.raises(AssertionError):
        sequence_batch_views.check(model, wrong, 5, state, reference_values)


def test_wrong_device_address(transaction, monkeypatch):
    _, model, retained = transaction
    snapshot, _, state, reference_values = retained[0]
    launch = type(snapshot.launch)
    upload = launch.upload

    def swap_rows(owner, array, name):
        if name == 'env_ids':
            array = array.copy()
            array.flat[:2] = 0
        return upload(owner, array, name)

    monkeypatch.setattr(launch, 'upload', swap_rows)
    wrong = snapshot.read(**sequence_batch_views.SELECT)
    with pytest.raises(AssertionError, match='env_ids'):
        sequence_batch_views.check(model, wrong, 1, state, reference_values)


def check_frame_touch(entry, actual, index):
    expected, rules = touch.reference(entry)
    result, = touch.score(level='3', frame=index, entry=entry, actual=actual)
    for row in result.result.results:
        assert row.ok, row.line()
    compare_touch({key: actual[key] for key in expected}, expected, rules, len(entry['time']))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_crossing_and_contributions(dtype):
    case, = touch.cases('touch', 17)
    sim = Sim(case['source'], case['nenv'], dtype=dtype)
    sim.write(**{key: value.astype(dtype) for key, value in case['inputs'].items()})
    history = []
    for index, frame in enumerate(case['frames']):
        sim.write(**{key: value.astype(dtype) for key, value in frame.items()})
        entry = sim.read(*touch.STATE, 'qfrc_applied')
        model, states = touch.replay(entry)
        sim.step()
        actual = sim.read(*case['outputs'])
        readings = actual['sensordata']
        expected = np.stack([data.sensordata for data in states])
        assert_fields(actual, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
        np.testing.assert_array_equal(readings[expected == 0], 0)
        np.testing.assert_array_equal(readings[:, 1], entry['qpos'][:, 0])
        if dtype == np.float32:
            check_frame_touch(entry, actual, index)
        if index == 2:
            for data in states:
                assert data.ncon == 2
                forces = np.empty((2, 6))
                for point in range(data.ncon):
                    mujoco.mj_contactForce(model, data, point, forces[point])
                assert np.all(forces[:, 0] > 0)
                left = np.argmin(data.contact.pos[:, 0])
                np.testing.assert_array_equal(data.sensordata[[0, 2]], [forces[:, 0].sum(), forces[left, 0]])
        history.append(readings)
    assert np.all(history[0][:, 2] == 0)
    assert np.all(history[2][:, 2] > 0)
    assert np.all(history[4][:, 2] == 0) and np.all(history[4][:, 0] > 0)
    assert not actual['ncon'].any() and not history[-1][:, [0, 2]].any()


@pytest.mark.parametrize('fault,message', [('binding', 'sensordata'), ('stale', 'stale touch'),
                                           ('neighbor', 'adjacent joint')])
def test_reject_bad_channel(fault, message):
    case, = touch.cases('touch', 3)
    sim = Sim(case['source'], case['nenv'])
    sim.write(**case['inputs'])
    for index, frame in enumerate(case['frames']):
        sim.write(**frame)
        entry = sim.read(*touch.STATE, 'qfrc_applied')
        sim.step()
        actual = sim.read(*case['outputs'])
        if index == 2:
            loaded = actual['sensordata'].copy()
            if fault != 'stale':
                break
    check_frame_touch(entry, actual, index)
    readings = actual['sensordata']
    if fault == 'binding':
        readings[:, [0, 2]] = readings[:, [2, 0]]
    elif fault == 'neighbor':
        readings[:, 1] = readings[:, 0]
    else:
        assert not actual['ncon'].any()
        readings[:, 0] = loaded[:, 0]
    with pytest.raises(ValueError, match=message):
        check_frame_touch(entry, actual, index)


def test_resident_partial_reset():
    case, = touch.cases('touch', 11)
    count = 129
    case['nenv'] = count
    case['inputs'] = {key: np.resize(value, (count, 2)) for key, value in case['inputs'].items()}
    sim, _ = warm_up(case)
    sim.reset()
    sim.write(**case['inputs'])
    for index in range(4):
        entry = sim.read(*touch.STATE, 'qfrc_applied')
        sample = measure_touch(sim, count, case['segments'])
        steps = sample['plan']['steps']
        names = [step['segment'] for step in steps]
        assert names.index('contact_assemble') < names.index('solve_cg') < names.index('sensor_touch')
        launches = steps[names.index('sensor_touch')]['launches']
        assert [(event['kernel'], event['nenv']) for event in launches] == [('sensor_touch', 128), ('sensor_touch', 1)]
        actual = sim.read(*case['outputs'])
        check_frame_touch(entry, actual, index)
        if index == 2:
            ids = [0, 128]
            assert np.all(actual['sensordata'][ids, 0] > 0)
            sim.reset(ids, qpos=np.full((2, 2), [0, .5], np.float32))
            after = sim.read('time', 'sensordata', 'qpos', 'qvel')
            for name, values in after.items():
                np.testing.assert_array_equal(values[1:128], actual[name][1:128])
                np.testing.assert_array_equal(values[ids], [[0, .5]] * 2 if name == 'qpos' else 0)
    assert not actual['ncon'][ids].any() and not actual['sensordata'][ids].any()
    assert np.all(actual['sensordata'][1:128, 2] > 0)


MJCF = """
<mujoco>
  <option timestep="0.013"><flag constraint="disable"/></option>
  <worldbody>
    <body pos="0.3 0.4 0.5" quat="0 1 0 0"><freejoint/>
      <geom size="0.1" mass="2" contype="0" conaffinity="0"/>
    </body>
    <body><joint name="hinge" ref="13"/><geom size="0.2" mass="3"/>
      <body><joint name="slide" type="slide" ref="-0.3"/>
        <geom size="0.1" mass="1"/></body>
    </body>
    <body mocap="true" pos="1 2 3" quat="0 0 1 0"/>
  </worldbody>
  <actuator><general joint="hinge" dyntype="filter" dynprm="0.2"/></actuator>
  <keyframe>
    <key name="first"/>
    <key name="other" time="1.7" qpos="1 2 3 0 0 0 1 0.7 -0.8"
      qvel="1 2 3 4 5 6 7 8" act="0.4" ctrl="-0.2"
      mpos="4 5 6" mquat="0 1 0 0"/>
  </keyframe>
</mujoco>
"""
URDF = """
<robot name="test">
  <link name="base"/>
  <link name="arm"><inertial><mass value="2"/>
    <inertia ixx="0.1" iyy="0.2" izz="0.2" ixy="0" ixz="0" iyz="0"/>
  </inertial></link>
  <joint name="hinge" type="continuous"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 1 0"/>
  </joint>
</robot>
"""
STATE = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "time")


@pytest.fixture
def recorder_cleanup():
    launcher.set_recorder(None)
    yield
    launcher.set_recorder(None)


def expected_state(model, keyframe=None):
    data = mujoco.MjData(model)
    if keyframe is None:
        mujoco.mj_resetData(model, data)
    else:
        mujoco.mj_resetDataKeyframe(model, data, keyframe)
    return {name: np.asarray(getattr(data, name)).copy() for name in STATE}


def assert_state(sim, expected, ids=None):
    for name, actual in sim.read(*STATE, env_ids=ids).items():
        value = np.asarray(expected[name], dtype=actual.dtype).reshape(actual.shape[1:])
        np.testing.assert_array_equal(actual, np.broadcast_to(value, actual.shape))


@pytest.mark.parametrize("source_kind", ["mjcf_path", "mjcf_str_path", "urdf_path", "urdf_str_path", "text", "model"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sources_and_initial_state(recorder_cleanup, tmp_path, source_kind, dtype):
    if source_kind.startswith("urdf"):
        path = tmp_path / "arm.urdf"
        path.write_text(URDF)
        model = mujoco.MjModel.from_xml_path(str(path))
    else:
        path = tmp_path / "scene.xml"
        path.write_text(MJCF)
        model = mujoco.MjModel.from_xml_string(MJCF)
    source = {"mjcf_path": path, "mjcf_str_path": str(path), "urdf_path": path,
              "urdf_str_path": str(path), "text": MJCF, "model": model}[source_kind]
    sim = Sim(source, nenv=3, device="reference", dtype=dtype)
    assert_state(sim, expected_state(model))
    assert all(value.dtype == dtype for value in sim.read(*STATE).values())


@pytest.mark.parametrize("nenv", [0, 1, 129])
def test_environment_counts_and_default_precision(recorder_cleanup, nenv):
    sim = Sim(MJCF, nenv=nenv, device="reference")
    assert sim.read("qvel")["qvel"].shape == (nenv, 8)
    assert sim.read("time")["time"].dtype == np.float32
    assert sim.read() == {}


def test_zero_environments_step_on_trainium_inside_envs_per_partition(recorder_cleanup):
    import neuron_sim as ns

    with ns.envs_per_partition(2):
        sim = Sim(MJCF, nenv=0, device="trn")
        sim.step(1)
    assert sim.read("qpos")["qpos"].shape == (0, sim._model.nq)
    assert sim.read("qvel")["qvel"].shape == (0, sim._model.nv)


def test_read_and_write_do_not_alias(recorder_cleanup):
    sim = Sim(MJCF, nenv=3)
    initial_qpos = sim.read("qpos")["qpos"]
    value = np.full_like(initial_qpos, 0.25)
    sim.write(qpos=value)
    value[:] = -5
    result = sim.read("qpos")["qpos"]
    np.testing.assert_array_equal(result, 0.25)
    result[:] = 90
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], 0.25)
    assert not np.array_equal(initial_qpos, result)


def test_subset_read_and_write_all_fields(recorder_cleanup):
    sim = Sim(MJCF, nenv=4)
    before = sim.read(*STATE)
    ids = [3, 1]
    values = {name: np.full_like(value[ids], index + 0.125)
              for index, (name, value) in enumerate(before.items())}
    sim.write(env_ids=ids, **values)
    for name, value in sim.read(*STATE).items():
        np.testing.assert_array_equal(value[[0, 2]], before[name][[0, 2]])
        np.testing.assert_array_equal(sim.read(name, env_ids=ids)[name], values[name])


@pytest.mark.parametrize("name", ["qacc", "flags", "overflow_count", "qacc_warmstart", "unknown", "nenv"])
def test_reject_nonwritable_fields(recorder_cleanup, name):
    sim = Sim(MJCF, nenv=2)
    before = sim.read("time")["time"]
    with pytest.raises(ValueError):
        sim.write(time=np.ones(2, np.float32), **{name: np.zeros(2, np.float32)})
    np.testing.assert_array_equal(sim.read("time")["time"], before)


@pytest.mark.parametrize("value, error", [
    (np.zeros((2, 8), np.float64), TypeError), (np.zeros((2, 8), np.int32), TypeError),
    (np.zeros((8,), np.float32), ValueError), (np.zeros((1, 8), np.float32), ValueError),
    ([[0] * 8] * 2, TypeError), (np.zeros((2, 8), np.complex64), TypeError),
])
def test_reject_bad_values_atomically(recorder_cleanup, value, error):
    sim = Sim(MJCF, nenv=2)
    with pytest.raises(error):
        sim.write(time=np.ones(2, np.float32), qvel=value)
    np.testing.assert_array_equal(sim.read("time")["time"], 0)


@pytest.mark.parametrize("ids, error", [([-1], IndexError), ([3], IndexError),
                                        ([[0]], TypeError), ([0.5], TypeError), ([True], TypeError)])
def test_bad_environment_selection(recorder_cleanup, ids, error):
    sim = Sim(MJCF, nenv=3)
    for operation in (lambda: sim.read("qpos", env_ids=ids),
                      lambda: sim.write(env_ids=ids), lambda: sim.reset(ids)):
        with pytest.raises(error):
            operation()
    with pytest.raises(ValueError):
        sim.read("unknown")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["default", "override", "keyframe", "keyframe_override"])
def test_reset_only_selected_environments(recorder_cleanup, dtype, mode):
    model = mujoco.MjModel.from_xml_string(MJCF)
    sim = Sim(model, nenv=4, dtype=dtype)
    for field in fields(sim._data):
        if field.name in ("nenv", "dtype"):
            continue
        value = getattr(sim._data, field.name)
        for env in range(4):
            value[env] = env + 11
    before = sim.read(*sim._fields)
    kwargs = {"keyframe": 1} if "keyframe" in mode else {}
    expected = expected_state(model, kwargs.get("keyframe"))
    if "override" in mode:
        kwargs.update(qpos=np.full((2, model.nq), 0.125, dtype),
                      qvel=np.full((2, model.nv), -0.25, dtype))
        expected.update(qpos=kwargs["qpos"][0], qvel=kwargs["qvel"][0])
    sim.reset([3, 1], **kwargs)
    assert_state(sim, expected, [3, 1])
    for name, value in sim.read(*sim._fields).items():
        np.testing.assert_array_equal(value[[0, 2]], before[name][[0, 2]])
    for name in ("flags", "overflow_count", "qacc_warmstart"):
        np.testing.assert_array_equal(sim.read(name, env_ids=[3, 1])[name], 0)


def test_reset_all_empty_and_invalid(recorder_cleanup):
    sim = Sim(MJCF, nenv=2)
    sim.write(time=np.ones(2, np.float32))
    sim.reset([])
    np.testing.assert_array_equal(sim.read("time")["time"], 1)
    for keyframe, error in [(2, IndexError), (-1, IndexError), (True, TypeError), ("other", TypeError)]:
        with pytest.raises(error):
            sim.reset(keyframe=keyframe)
    with pytest.raises(ValueError):
        sim.reset(qpos=np.zeros((1, 9), np.float32))
    np.testing.assert_array_equal(sim.read("time")["time"], 1)
    sim.reset()
    assert_state(sim, expected_state(mujoco.MjModel.from_xml_string(MJCF)))


def install_segments(monkeypatch, sim, events):
    schedule = plan.build_plan(sim._model)
    for step in schedule.steps:
        if step.kind != "segment":
            continue
        module = ModuleType(ops.label(step.name, "reference"))

        def run(model, data, name=step.name, stage=step.stage):
            assert model.dtype == data.dtype
            events.append(name)
            if stage == "integrate":
                return data.replace(time=data.time + 0.125, qvel=data.qvel + 1)
            return data

        module.run = run
        monkeypatch.setitem(registry._PROVIDED, ("reference", step.name), module)
    return schedule


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dispatch_forward_steps_and_accounting(recorder_cleanup, monkeypatch, dtype):
    sim = Sim(MJCF, nenv=3, dtype=dtype)
    events = []
    schedule = install_segments(monkeypatch, sim, events)
    assert sim.accounting()["total_segments"] == 0
    sim.forward()
    forward_steps = [step for step in schedule.steps if step.stage != "integrate"]
    assert events == [step.name for step in forward_steps if step.kind == "segment"]
    np.testing.assert_array_equal(sim.read("time")["time"], 0)
    report = sim.accounting()
    assert report["total_segments"] == len(forward_steps)
    assert report["host_segments"] == len(forward_steps)
    assert report["chip_fraction"] == {"segments": 0.0, "instructions": None, "seconds": None}
    events.clear()
    sim.step(3)
    assert events == [step.name for step in schedule.steps if step.kind == "segment"] * 3
    np.testing.assert_array_equal(sim.read("time")["time"], 0.375)
    np.testing.assert_array_equal(sim.read("qvel")["qvel"], 3)
    assert sim.accounting()["total_segments"] == 3 * len(schedule.steps)
    report["totals"]["calls"] = -1
    assert sim.accounting()["totals"]["calls"] > 0
    events.clear()
    sim.step(0)
    assert events == []
    sim.step()
    assert sim.accounting()["total_segments"] == len(schedule.steps)


def test_recorders_belong_to_instances(recorder_cleanup, monkeypatch):
    first, second = Sim(MJCF), Sim(MJCF)
    schedule = install_segments(monkeypatch, first, [])
    first.forward()
    count = len(plan.forward_steps(schedule))
    assert first.accounting()["total_segments"] == count
    assert second.accounting()["total_segments"] == 0
    second.step(2)
    assert second.accounting()["total_segments"] == 2 * len(schedule.steps)
    assert first.accounting()["total_segments"] == count


def test_flags_snapshot(recorder_cleanup):
    sim = Sim(MJCF, nenv=3)
    sim._data.flags[:] = [1, 0, 1]
    sim._data.overflow_count[:, 0] = [2, 0, 4]
    report = sim.flags()
    assert set(report) == {"flags", "decoded", "overflow_count", "counters"}
    np.testing.assert_array_equal(report["decoded"]["BAD_STATE"], [True, False, True])
    report["flags"][:] = 0
    report["overflow_count"][:] = 0
    report["decoded"]["BAD_STATE"][:] = False
    np.testing.assert_array_equal(sim.flags()["flags"], [1, 0, 1])
    np.testing.assert_array_equal(sim.flags()["overflow_count"][:, 0], [2, 0, 4])


def test_registered_counter_columns(recorder_cleanup):
    sim = Sim("<mujoco/>", nenv=2)
    names = [name for module in layout.extensions() for name in getattr(module, "COUNTERS", ())]
    assert {"contact_overflow", "raster_overflow"} <= set(names)
    counts = sim._data.overflow_count
    assert counts.shape == (2, len(names))
    for name in names:
        np.testing.assert_array_equal(sim.flags()["counters"][name], [0, 0])
    counts[:] = np.arange(1, counts.size + 1).reshape(counts.shape)
    report = sim.flags()
    for column, name in enumerate(names):
        np.testing.assert_array_equal(report["counters"][name], counts[:, column])
    with pytest.raises(ValueError, match="fewer columns"):
        flags.counters(counts[:, :-1])
    sim.reset()
    for name in names:
        np.testing.assert_array_equal(sim.flags()["counters"][name], [0, 0])


def test_no_registered_counters(recorder_cleanup, monkeypatch):
    monkeypatch.setattr(layout, "EXTENSION_MODULES", ())
    report = Sim("<mujoco/>").flags()
    assert report["counters"] == {}
    np.testing.assert_array_equal(report["overflow_count"], [[0]])


@pytest.mark.parametrize("device,dtype,error", [
    ("sim", np.float64, TypeError), ("reference", np.float16, TypeError),
    ("reference", np.int32, TypeError), ("trn", np.float64, TypeError),
    ("unknown", np.float32, ValueError),
])
def test_device_and_precision_rejection(recorder_cleanup, device, dtype, error):
    with pytest.raises(error):
        Sim(MJCF, device=device, dtype=dtype)


@pytest.mark.parametrize("n,error", [(True, TypeError), (1.2, TypeError), (-1, ValueError)])
def test_invalid_step_count(recorder_cleanup, n, error):
    with pytest.raises(error):
        Sim(MJCF).step(n)


@pytest.mark.parametrize("nenv,error", [(True, TypeError), (1.2, TypeError), (-1, ValueError)])
def test_invalid_environment_count(recorder_cleanup, nenv, error):
    with pytest.raises(error):
        Sim(MJCF, nenv=nenv)


def test_simulator_error_propagates_unchanged(recorder_cleanup, monkeypatch):
    sim = Sim(MJCF, device="sim")
    assert sim.read("time")["time"].dtype == np.float32
    missing = launcher.MissingSegment("deliberately unavailable simulator segment")

    def fail(model, data, segment, *, device):
        assert device == "sim"
        raise missing

    monkeypatch.setattr(launcher, "run_segment", fail)
    for operation in (sim.forward, sim.step):
        with pytest.raises(launcher.MissingSegment) as caught:
            operation()
        assert str(caught.value).endswith(str(missing))
        assert caught.value.__cause__ is missing


def test_real_missing_simulator_adapter(recorder_cleanup, monkeypatch):
    monkeypatch.setitem(sys.modules, "neuron_sim.runtime.conv", None)
    sim = Sim(MJCF, device="sim")
    with pytest.raises(RuntimeError, match="the kernel runtime"):
        sim.forward()


def test_launcher_exception_identity(recorder_cleanup, monkeypatch):
    sim = Sim(MJCF, device="sim")
    error = launcher.MissingSegment("missing required segment")

    def fail(model, data, *, device, nstep):
        assert device == "sim"
        raise error

    monkeypatch.setattr(launcher, "run_plan", fail)
    for operation in (sim.forward, sim.step):
        with pytest.raises(launcher.MissingSegment) as caught:
            operation()
        assert caught.value is error
