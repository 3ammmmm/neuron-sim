"""Public indexed reset, including physical padding and the next two endpoints.

Public Trainium indexed reset and resident restart.
"""

import json
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, step_extension
from neuron_sim.io.reset import reset_pose_publication, step_index_reset
from neuron_sim.render.export import step_pose_export
from tests.support import fixtures as testing
from neuron_sim.sim import Sim
from neuron_sim.io.reset.indexed_reset_step.static import FIELDS
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.support.cases import reset_sequence as sequence
from tests.support.cases import capability_extension_cases as history
from tests.io.reset.test_step_index_reset_behaviour import FORWARD, TOLERANCES
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

XML = '<mujoco><worldbody><body><joint type="slide"/><geom size="0.1"/></body></worldbody></mujoco>'
CHIP = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['chip']['integrate_euler']['*']
STATE = ('time', 'qpos', 'qvel', 'qacc_warmstart')


@pytest.fixture(scope='module')
def plain():
    return Sim(mujoco.MjModel.from_xml_string(XML), 128, 'trn')


@pytest.mark.parametrize('ids,kwargs,error', [
    ([-1], {}, IndexError), ([128], {}, IndexError), ([2, 1, 2], {}, ValueError),
    ([True, 2], {}, TypeError), ([1], {'qpos': np.zeros((2, 1), np.float32)}, ValueError),
    ([2], {'qvel': np.zeros((1, 1))}, TypeError), ([1], {'keyframe': 0}, IndexError),
])
def test_reject_before_device_io(plain, monkeypatch, ids, kwargs, error):
    from neuron_sim.runtime import device as _device
    before = plain.read(*FIELDS)
    report = plain.accounting()
    with monkeypatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before validation'))
        with pytest.raises(error):
            step_index_reset.reset(plain, ids, **kwargs)
    assert plain.accounting() == report
    for name, value in plain.read(*FIELDS).items():
        assert value.tobytes() == before[name].tobytes(), name


@pytest.mark.parametrize('source', [None, 'time', 'qvel', 'int32', 'host'])
def test_invalid_initial_before_pack(plain, monkeypatch, source):
    from neuron_sim.runtime import device as _device
    data = plain._data
    if source == 'int32':
        handles = [_device._upload_batch(np.zeros((128, 1), np.int32), 'qpos', None)]
    elif source == 'host':
        handles = [np.zeros((128, 1), np.float32)]
    else:
        handles = [] if source is None else data.tensors[source]
    tensors = {**data.tensors, 'qpos': handles}
    initial = data.replace(tensors=tensors)
    before = plain.read(*FIELDS)
    report = plain.accounting()
    with monkeypatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before validation'))
        with pytest.raises(ValueError, match='initial'):
            step_index_reset.reset(plain, [3], initial=initial)
    assert plain.accounting() == report
    for name, value in plain.read(*FIELDS).items():
        assert value.tobytes() == before[name].tobytes(), name


def test_empty_and_all_without_pose(plain):
    seed = np.arange(128, dtype=np.float32)[:, None] + 1
    plain.write(qvel=seed)
    before = plain.accounting()
    empty = step_index_reset.reset(plain, [])
    assert not empty.selected.any() and (empty.request_index == -1).all()
    assert plain.accounting() == before
    np.testing.assert_array_equal(plain.read('qvel')['qvel'], seed)
    receipt = step_index_reset.reset(plain)
    np.testing.assert_array_equal(receipt.request_index, np.arange(128))
    assert receipt.selected.all()
    np.testing.assert_array_equal(plain.read('qvel')['qvel'], 0)
    with pytest.raises(ValueError, match='not enabled'):
        step_pose_export.read(plain)


def test_resident_initial_with_ordered_override(plain):
    seed = np.arange(128, dtype=np.float32)[:, None] + 1
    plain.write(qpos=seed, qvel=-seed)
    initial = plain._data
    with pytest.raises(ValueError, match='conflicting'):
        step_index_reset.reset(plain, [2], initial=initial, keyframe=0)
    step_index_reset.reset(plain)
    ids = [91, 2]
    override = np.array([[4], [8]], np.float32)
    receipt = step_index_reset.reset(plain, ids, initial=initial, qvel=override)
    actual = plain.read('qpos', 'qvel')
    expected = np.zeros_like(seed)
    expected[ids] = seed[ids]
    np.testing.assert_array_equal(actual['qpos'], expected)
    expected[ids] = override
    np.testing.assert_array_equal(actual['qvel'], expected)
    np.testing.assert_array_equal(receipt.request_index[ids], [0, 1])


def test_partial_extension_history():
    sim = Sim(mujoco.MjModel.from_xml_string(XML), 129, 'trn')
    specs = tuple(layout.FieldSpec(name, (2,), kind, 'advance', name)
                  for name, kind in [('queue', 'real'), ('random_stream', 'int'), ('queued_step', 'int')])
    extension = replace(ADVANCE, state=(*ADVANCE.state, *specs))
    stream = np.arange(258, dtype=np.int32).reshape(129, 2) + 2**27
    seed = dict(memory=np.full((129, 1), -3, np.float32), queue=stream.view(np.float32),
                random_stream=stream, queued_step=stream.copy())
    step_extension.enable(sim, extension, **seed)
    rows = [128, 1]
    step_index_reset.reset(sim, rows)
    for name, actual in step_extension.read_state(sim).items():
        assert actual.tobytes() == seed[name].tobytes(), name
    step_index_reset.reset(sim, rows, history_fields=('memory', 'queued_step'))
    seed['memory'][rows] = 2
    seed['queued_step'][rows] = -1
    for name, actual in step_extension.read_state(sim).items():
        assert actual.tobytes() == seed[name].tobytes(), name


def _frame(sim, keys, generation, counter, updated):
    ids = np.arange(sim._data.nenv)[::-1]
    frame = step_pose_export.read(sim, ids)
    assert [(obj.kind, obj.model_id) for obj in frame.objects] == keys
    raw = sim.read('qpos', 'time', env_ids=ids)
    np.testing.assert_array_equal(frame.generation, generation[ids])
    np.testing.assert_array_equal(frame.frame, counter[ids])
    np.testing.assert_array_equal(frame.updated, updated[ids])
    np.testing.assert_array_equal(frame.time, raw['time'])
    for slot, (kind, index) in enumerate(keys):
        expected = np.zeros((len(ids), 3), np.float32)
        rotation = np.eye(3)
        if kind == 'geom' or index:
            expected[:, 2] = raw['qpos'][:, 0]
        if kind == 'geom' and len(ids) > 1:
            expected[:, 0] = .25
            rotation = np.diag([1, -1, -1])
        np.testing.assert_array_equal(frame.xpos[:, slot], expected)
        np.testing.assert_array_equal(frame.xmat[:, slot], np.broadcast_to(rotation, (len(ids), 3, 3)))
    return frame


def _compare(actual, expected):
    maximum = 0.
    for name, value in actual.items():
        rule = CHIP[name]
        reference = expected[name].astype(np.float64)
        ratio = np.abs(value - reference) / ((np.abs(reference) + rule['floor']) * rule['float32'])
        assert ratio.max() <= 1, (name, ratio.max())
        maximum = max(maximum, float(ratio.max()))
    return maximum


@pytest.mark.parametrize('size,ids', [(1, [0]), (129, [128, 3, 127, 0])])
def test_public_endpoints(size, ids, monkeypatch, record_property):
    xml = XML if size == 1 else XML.replace('<geom ', '<geom pos="0.25 0 0" quat="0 1 0 0" ')
    model = mujoco.MjModel.from_xml_string(xml)
    sim, numpy_ref = Sim(model, size, 'trn'), Sim(model, size, 'reference')
    seed = np.arange(size, dtype=np.float32)[:, None] + 1
    start = dict(qpos=seed, qvel=-seed / 4)
    sim.write(**start)
    numpy_ref.write(**start)
    keys = [('body', 0), ('body', 1), ('geom', 0)]
    if size == 1:
        step_pose_export.enable(sim)
    else:
        keys.reverse()
        step_pose_export.enable(sim, keys)
    zeros = np.zeros(size, np.int64)
    first = _frame(sim, keys, zeros, zeros, np.ones(size, bool))
    for batch in sim._data.tensors['qacc_warmstart']:
        batch.write_from_numpy(np.full(batch.shape, 31, np.float32))
    numpy_ref._data.qacc_warmstart.fill(31)
    before = {name: [tensor.numpy() for tensor in sim._data.tensors[name]] for name in STATE}
    overrides = np.arange(len(ids), dtype=np.float32)[:, None] - 12
    request = dict(qpos=overrides, qvel=-overrides)
    selected = np.isin(np.arange(size), ids)
    order = np.full(size, -1, np.intp)
    order[ids] = np.arange(len(ids))
    reset = step_index_reset.reset if size == 1 else reset_pose_publication.reset
    baseline = sim.accounting()
    reads = []
    tensor_type = type(sim._data.tensors['time'][0])
    original = tensor_type.numpy

    def observe(tensor):
        reads.append(tensor.name)
        return original(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(tensor_type, 'numpy', observe)
        receipt = reset(sim, ids, **request)
    report = sim.accounting()
    batches = [1] if size == 1 else [128, 1]
    assert reads == ['selected'] * len(batches) + ['request_index'] * len(batches)
    assert report['totals']['bytes_out'] - baseline['totals']['bytes_out'] == 2 * len(batches) * 128 * 4
    assert report['copies']['in'] > baseline['copies']['in'] and not report['host_segments']
    for segment in ('indexed_reset_pack', 'indexed_reset_step', 'indexed_reset_unpack', 'step_pose_reset'):
        events = [event for event in report['launches'] if event['segment'] == segment]
        repetitions = len(events) // len(batches) if segment == 'indexed_reset_pack' else 1
        assert repetitions and [event['nenv'] for event in events] == batches * repetitions
        assert all(event['executed'] == 'chip' for event in events)
    np.testing.assert_array_equal(receipt.selected, selected)
    np.testing.assert_array_equal(receipt.request_index, order, strict=True)
    step_index_reset.reset(numpy_ref, ids, **request)
    for name, blocks in before.items():
        expected = np.concatenate(blocks)
        expected[ids] = getattr(numpy_ref._data, name)[ids]
        actual = np.concatenate([tensor.numpy() for tensor in sim._data.tensors[name]])
        assert actual.tobytes() == expected.tobytes(), name
    _frame(sim, keys, selected.astype(np.int64), zeros, selected)
    np.testing.assert_array_equal(first.generation, 0)
    trajectory = []
    maximum = 0.
    for count in (1, 2):
        for name, value in sim.read(*STATE).items():
            getattr(numpy_ref._data, name)[:] = value
        numpy_ref.step()
        sim.step()
        assert not sim.accounting()['host_copies']
        actual = sim.read(*STATE)
        maximum = max(maximum, _compare(actual, numpy_ref.read(*STATE)))
        trajectory.append(actual)
        _frame(sim, keys, selected.astype(np.int64), zeros + count, np.ones(size, bool))
    record_property('chip_ratio', maximum)
    if size > 1:
        again = step_index_reset.reset(sim, [128])
        _frame(sim, keys, selected.astype(np.int64) + again.selected, np.where(again.selected, 0, 2), again.selected)
        sim.reset(**start)
        for batch in sim._data.tensors['qacc_warmstart']:
            batch.write_from_numpy(np.full(batch.shape, 31, np.float32))
        for actual in trajectory:
            sim.step()
            for name, reference in sim.read(*STATE).items():
                assert actual[name][~selected].tobytes() == reference[~selected].tobytes(), name


def test_publication_abort_and_retry(monkeypatch):
    from neuron_sim.runtime import device as _device
    sim = Sim(mujoco.MjModel.from_xml_string(XML), 1, 'trn')
    step_pose_export.enable(sim)
    original = sim._data
    endpoint = step_pose_export._endpoint
    keys = [('body', 0), ('body', 1), ('geom', 0)]
    zeros = np.zeros(1, np.int64)
    updated = np.ones(1, bool)

    with monkeypatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before validation'))
        with pytest.raises(ValueError, match='duplicate'):
            step_index_reset.reset(sim, [0, 0])
    assert sim._data is original
    _frame(sim, keys, zeros, zeros, updated)

    def abort(staged, reset_only):
        endpoint(staged, reset_only=reset_only)
        raise RuntimeError('abort after publication')

    with monkeypatch.context() as patch:
        patch.setattr(step_pose_export, '_endpoint', abort)
        for position in (3, 7):
            with pytest.raises(RuntimeError, match='abort after publication'):
                step_index_reset.reset(sim, [0], qpos=np.array([[position]], np.float32))
            assert sim._data is original
            np.testing.assert_array_equal(sim.read('qpos')['qpos'], 0)
            _frame(sim, keys, zeros, zeros, updated)
    step_index_reset.reset(sim, [0], qpos=np.array([[9]], np.float32))
    assert sim._data.tensors['pose_reset'] is original.tensors['pose_reset']
    _frame(sim, keys, zeros + 1, zeros, updated)


ENTRY = (*sequence.STATE, 'ctrl')
OUTPUT = (*sequence.FIELDS, *FORWARD, 'memory')
MODES = ('pose', 'keyframe', 'default', 'empty')


def cases(capability, seed):
    if capability != 'indexed_reset':
        raise ValueError('expected indexed_reset')
    for case in sequence.cases(capability, seed):
        if case['nenv'] in (128, 129):
            yield dict(case, source=case['source'].replace('solver="CG"', 'solver="Newton"'))


def _memory(size, width):
    return np.broadcast_to(np.arange(size, dtype=np.float32)[:, None] + 2, (size, width)).copy()


def _warm(size):
    case = next(item for item in cases('indexed_reset', 0) if item['nenv'] == size)
    declaration = next(history.cases(history.CAPABILITY, 0))['extensions']
    memory = _memory(size, case['inputs']['qvel'].shape[1])
    return extension_case_runner.warm_up(dict(case, extensions=declaration, initial=dict(memory=memory)))


def _exact(actual, expected):
    for name, want in expected.items():
        got = actual[name]
        assert got.shape == want.shape and got.dtype == want.dtype and got.tobytes() == want.tobytes(), name


def _advance(model, entry):
    row = mujoco.MjData(model)
    result = {name: np.empty((len(entry['time']), *np.shape(getattr(row, name)))) for name in (*ENTRY, *FORWARD)}
    for env in range(len(entry['time'])):
        mujoco.mj_resetData(model, row)
        for name in ENTRY:
            setattr(row, name, entry[name][env])
        mujoco.mj_step(model, row)
        assert not row.warning.number.any()
        for name, values in result.items():
            values[env] = getattr(row, name)
    return result


def _ratios(actual, expected, *, replay):
    ratios = {}
    for name in (*sequence.STATE, *FORWARD):
        segment, field = ('integrate_euler' if replay else 'step'), name
        if name in FORWARD:
            segment = 'forward'
            if name in ('qfrc_spring', 'qfrc_damper'):
                field = 'qfrc_passive'
        elif not replay and name == 'qacc_warmstart':
            segment, field = 'forward', 'qacc'
        rule = TOLERANCES[segment]['*'][field]
        bound = rule['float32'] * (np.abs(expected[name]) + rule['floor'])
        ratios[name] = float(np.max(abs(actual[name] - expected[name]) / bound))
        assert np.isfinite(ratios[name]) and (not replay or ratios[name] <= 1), (name, ratios[name])
    return ratios


def _measure_reset(sim, event, size):
    from neuron_sim.runtime import device as _device
    runtime, session = _device._runtime()
    tensor_type = runtime.NrtpyTensor
    execute, upload, download = type(session).execute, tensor_type.from_numpy, tensor_type.numpy
    times, uploads, reads = [], [], []

    def observed(instance, *args, **kwargs):
        start = perf_counter()
        result = execute(instance, *args, **kwargs)
        times.append(perf_counter() - start)
        return result

    def incoming(array, name, **kwargs):
        uploads.append((name, array.nbytes))
        return upload(array, name, **kwargs)

    def outgoing(tensor):
        value = download(tensor)
        reads.append((tensor.name, value.nbytes))
        return value

    start = sim.accounting()
    with (patch.object(type(session), 'execute', observed),
          patch.object(tensor_type, 'from_numpy', staticmethod(incoming)),
          patch.object(tensor_type, 'numpy', outgoing),
          patch.object(sim, '_store', side_effect=AssertionError('host reset write'))):
        tick = perf_counter()
        receipt = step_index_reset.reset(sim, history_fields=('memory',), **event)
        seconds = perf_counter() - tick
    end = sim.accounting()
    ids = event['env_ids']
    order = np.full(size, -1, np.intp)
    order[ids] = np.arange(len(ids))
    np.testing.assert_array_equal(receipt.selected, order >= 0, strict=True)
    np.testing.assert_array_equal(receipt.request_index, order, strict=True)
    launches = end['launches'][len(start['launches']):]
    assert seconds > 0 and len(times) == len(launches) == end['total_segments'] - start['total_segments']
    assert all(item['executed'] == 'chip' and 0 < elapsed <= item['seconds']
               for item, elapsed in zip(launches, times, strict=True))
    boundary = dict(seconds=seconds, launches=len(launches), events=launches, execute_seconds=times,
                    uploads=uploads, reads=reads)
    for direction, transfers in (('in', uploads), ('out', reads)):
        key = f'bytes_{direction}'
        boundary[key] = end['totals'][key] - start['totals'][key]
        boundary[f'copies_{direction}'] = end['copies'][direction] - start['copies'][direction]
        assert boundary[key] == sum(count for _, count in transfers)
        assert boundary[f'copies_{direction}'] == len(transfers)
    if not len(ids):
        assert start == end and not times and not uploads and not reads
        return boundary
    batches = [min(128, size - offset) for offset in range(0, size, 128)]
    assert [name for name, _ in reads] == ['selected'] * len(batches) + ['request_index'] * len(batches)
    assert sorted(name for name, _ in uploads) == sorted(
        ['rows', 'requests', 'options', 'overrides', 'initial'] * len(batches))
    kernels = ('indexed_reset_pack', 'indexed_reset_step', 'indexed_reset_unpack')
    assert len(launches) > 2 * len(batches) and len(launches) % len(batches) == 0
    expected = [kernels[0]] * (len(launches) // len(batches) - 2) + list(kernels[1:])
    assert [(item['kernel'], item['nenv']) for item in launches] == [
        (kernel, rows) for kernel in expected for rows in batches]
    boundary['resources'] = {}
    for kernel in kernels:
        assert kernel not in start['segments']
        segment = end['segments'][kernel]
        assert segment['calls'] == segment['instruction_calls'] and sum(segment['instructions'].values()) > 0
        assert 0 < segment['sbuf_peak'] <= 212984
        boundary['resources'][kernel] = segment['devices']['trn']
    return boundary


def _reset(sim, event, restored, initial, previous):
    ids = event['env_ids']
    if len(ids):
        for name in ('efc_type', 'efc_id'):
            sim._store(name, ids, np.full_like(restored[name][ids], -1))
    before = sim.read(*OUTPUT)
    for name in ('efc_type', 'efc_id'):
        previous[name][ids] = -1
    _exact(before, previous)
    expected = before
    for name, value in expected.items():
        value[ids] = (restored if name in restored else initial)[name][ids]
    boundary = _measure_reset(sim, event, len(initial['time']))
    _exact(sim.read(*OUTPUT), expected)
    return boundary, expected


def _measure_step(sim, case):
    from neuron_sim.runtime import device as _device
    _, session = _device._runtime()
    execute = type(session).execute
    inputs = []
    entry = {name: [tensor.tensor_ref for tensor in sim._data.tensors[name]] for name in ('qpos', 'qvel')}

    def observe(instance, model, reads, writes):
        inputs.append(tuple(reads.values()))
        return execute(instance, model, reads, writes)

    with patch.object(type(session), 'execute', observe):
        sample = extension_case_runner.measure(sim, case['nenv'], (*case['segments'], 'solve_newton', 'slider_advance'))
    launches = sample['accounting']['launches']
    assembly = [reads for event, reads in zip(launches, inputs, strict=True)
                if event['kernel'] == 'constraint_assemble']
    for name, handles in entry.items():
        for handle, reads in zip(handles, assembly, strict=True):
            assert any(handle is source for source in reads), name
    return sample


def _prepare(sim, case, model):
    initial = {name: np.zeros_like(value) for name, value in sim.read(*OUTPUT).items()}
    initial['qpos'][:] = model.qpos0
    initial['memory'].fill(2)
    initial['efc_type'][:] = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    initial['efc_id'][:] = np.flatnonzero(model.jnt_limited).repeat(2)
    step_index_reset.reset(sim, history_fields=('memory',))
    _exact(sim.read(*OUTPUT), initial)
    sim.write(**case['inputs'])
    previous = initial | case['inputs']
    _exact(sim.read(*OUTPUT), previous)
    return initial, previous


def _run(sim, case):
    model = mujoco.MjModel.from_xml_string(case['source'])
    size = case['nenv']
    pre, reset, first, second = sequence.sequence(case)
    initial, previous = _prepare(sim, case, model)
    independent = {name: previous[name].astype(float) for name in ENTRY}
    steps, boundaries = [], []
    for frame in (pre, reset, first, second, reset, first):
        if frame.action == 'reset':
            boundary, previous = _reset(sim, frame.inputs, frame.expected, initial, previous)
            boundaries.append(boundary)
            ids = frame.inputs['env_ids']
            for name in ENTRY:
                independent[name][ids] = frame.expected[name][ids]
            continue
        sim.write(**frame.inputs)
        entry = sim.read(*OUTPUT)
        _exact(entry, previous | frame.inputs)
        sample = _measure_step(sim, case)
        previous = sim.read(*OUTPUT)
        replay = _advance(model, entry)
        independent = _advance(model, independent | frame.inputs)
        assembly = sequence.replay({name: entry[name] for name in ENTRY})
        testing.assert_fields(previous, {name: assembly[name] for name in sequence.ASSEMBLY},
                              'constraint_assemble', dtype=np.float32)
        _exact(previous, dict(ctrl=entry['ctrl'], time=replay['time'].astype(np.float32),
                              memory=entry['memory'] + previous['qvel']))
        account = sample['accounting']
        steps.append(dict(wall_seconds=sample['wall_seconds'], execute_seconds=sample['execute_seconds'],
                          launches=[[item['kernel'], item['nenv']] for item in account['launches']],
                          totals=account['totals'], copies=account['copies'],
                          replay=_ratios(previous, replay, replay=True),
                          independent=_ratios(previous, independent, replay=False)))
    return dict(name=case['name'], nenv=size, ids=reset.inputs['env_ids'].tolist(), resets=boundaries, steps=steps)


@pytest.fixture(scope='module', params=[(level, size) for level in ('3', '4') for size in (128, 129)])
def batch(request):
    level, size = request.param
    return level, size, _warm(size)


@pytest.mark.parametrize('mode', MODES)
def test_indexed_reset(batch, mode, record_property):
    level, size, (sim, allocations) = batch
    case = next(item for item in cases('indexed_reset', 0) if item['name'] == f'{mode}-{size}')
    record = _run(sim, case)
    record_property('record', json.dumps(dict(level=level, allocations=allocations, **record), allow_nan=False))


@pytest.fixture(scope='module')
def reset_sample(batch):
    _, size, (sim, _) = batch
    case = next(item for item in cases('indexed_reset', 0) if item['name'] == f'pose-{size}')
    pre, reset, *_ = sequence.sequence(case)
    initial, _ = _prepare(sim, case, mujoco.MjModel.from_xml_string(case['source']))
    sim.write(**pre.inputs)
    _measure_step(sim, case)
    _, expected = _reset(sim, reset.inputs, reset.expected, initial, sim.read(*OUTPUT))
    return sim, reset.inputs['env_ids'], expected


@pytest.mark.parametrize('field', ['efc_id', 'efc_type', 'memory', 'qacc_warmstart', 'time'])
def test_corrupt_reset(reset_sample, field):
    sim, selected, expected = reset_sample
    ids = np.array([1]) if field == 'time' else selected[:1]
    original = expected[field][ids]
    _exact(sim.read(*OUTPUT), expected)
    try:
        sim._store(field, ids, np.full_like(original, -7))
        with pytest.raises(AssertionError, match=field):
            _exact(sim.read(*OUTPUT), expected)
    finally:
        sim._store(field, ids, original)
