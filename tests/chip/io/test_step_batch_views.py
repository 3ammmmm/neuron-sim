"""Trainium post-integration publications against the independent slider ledger.

HBM isolation, device addressing and explicit transfer boundaries on Trainium.

Trainium publication and interleaved public snapshot transactions.
"""

import json
from time import perf_counter

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_view_step.static import BINDING
from tests.io.state.test_step_batch_views_behaviour import _check
from tests.support.cases.views_step_reference import Snapshot, Step, Write, views_step_reference
from neuron_sim.runtime import loader
from tests.support.cases.batch_views_compare_frames import MJCF, batch_views_compare_frames
from tests.support.cases.views_step_reference import FIELDS
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module', params=(1, 7, 129))
def device(request):
    sim = Sim(MJCF, request.param, device='trn', dtype=np.float32)
    views.enable(sim)
    yield sim
    launcher.set_recorder(None)


@pytest.fixture
def sim(device):
    device.reset()
    views.publish(device)
    return device


def test_transactions(sim):
    size = sim._data.nenv
    retained = []
    for event in views_step_reference(size, np.float32):
        if isinstance(event, Write):
            views.write(sim, env_ids=event.env_ids, **event.values)
        elif isinstance(event, Step):
            sim.step(event.count)
            if event.count:
                records = launcher.last_run()['steps']
                assert all(record['execution'] == 'chip' for record in records)
                assert records[-1]['segment'].startswith('views_batch_view_step_')
                assert sum(record['segment'] == records[-1]['segment'] for record in records) == event.count
        else:
            assert isinstance(event, Snapshot)
            saved = views.snapshot(sim)
            _check(event, saved.read(env_ids=None if event.full else event.env_ids))
            actual = sim.read(*event.expected, env_ids=event.env_ids)
            for name, expected in event.expected.items():
                assert_array_equal(actual[name], expected, strict=True)
            retained.append((event, saved))
    for event, saved in reversed(retained):
        _check(event, saved.read(env_ids=event.env_ids))


def test_carry_and_generation(sim):
    size = sim._data.nenv
    generation = np.arange(size, dtype=np.int64) + 2**43
    frame = np.resize(np.array([2**48 - 1, 65535, 2**32 - 1, 2**62], np.int64), size)
    views.publish(sim, generation=generation, frame=frame)
    sim.step(2)
    current = views.snapshot(sim).read()
    assert_array_equal(current['generation'], generation, strict=True)
    assert_array_equal(current['frame'], frame + 2, strict=True)
    views.publish(sim, generation=generation + 1, frame=np.zeros_like(frame))
    saved = views.snapshot(sim)
    assert_array_equal(sim.read('view_header')['view_header'][:, 4:8], 0)
    assert_array_equal(saved.frame, 0)
    assert_array_equal(saved.generation, generation + 1)
    views.publish(sim, generation=generation, frame=frame)
    assert_array_equal(views.snapshot(sim).committed, False)
    assert_array_equal(views.snapshot(sim).frame, 0)


def test_reject_incoherent_or_unready(sim):
    rows = np.arange(sim._data.nenv)
    sim.write(qpos=(rows[:, None] + 3).astype(np.float32))
    generation = (rows % 3 == 1).astype(np.int64) * 2**45
    frame = rows + 17
    ready = rows % 3 != 1
    versions = dict.fromkeys(BINDING.reads, (generation, frame))
    versions['cvel'] = generation, frame - (rows % 3 == 0)
    views.publish(sim, generation=generation, frame=frame, ready=ready, field_versions=versions)
    result = views.snapshot(sim).read()
    accepted = rows % 3 == 2
    assert_array_equal(result['committed'], accepted)
    assert_array_equal(result['generation'], generation)
    assert_array_equal(result['ready'], ready)
    assert_array_equal(result['frame'], np.where(accepted, frame, np.where(ready, 0, -1)))
    assert_array_equal(result['qpos'][:, 0, 0], np.where(accepted, rows + 3, 0))
    assert_array_equal(result['qpos_adr'][:, 0, 0], np.where(ready, 0, -1))
    views.publish(sim)
    assert_array_equal(views.snapshot(sim).frame, result['frame'] + 1)


def test_no_advance_or_partial_commit(sim, monkeypatch):
    size = sim._data.nenv
    before = views.snapshot(sim)
    sim.forward()
    sim.step(0)
    assert_array_equal(views.snapshot(sim).frame, 0)
    original = views._Launch.__call__
    calls = 0

    def fail_last(launch, kernel, *ports):
        nonlocal calls
        if kernel.segment == BINDING.segment and 'history' in kernel.input_names:
            calls += 1
            if calls == (size + 127) // 128:
                raise RuntimeError('last commit')
        return original(launch, kernel, *ports)

    monkeypatch.setattr(views._Launch, '__call__', fail_last)
    with pytest.raises(RuntimeError, match='last commit'):
        views.write(sim, qpos=np.ones((size, 1), np.float32), ctrl=np.full((size, 1), 2, np.float32))
    assert calls == (size + 127) // 128
    for actual in sim.read('qpos', 'ctrl', 'view_xpos').values():
        assert_array_equal(actual, 0)
    after = views.snapshot(sim)
    assert_array_equal(after.frame, before.frame)
    assert_array_equal(after.data.qpos, before.data.qpos)
    assert_array_equal(after.read()['xpos'], 0)


def test_snapshot_isolation(sim):
    size = sim._data.nenv
    events = views_step_reference(size, np.float32)
    initial, expected = next(events), next(events)
    views.write(sim, **initial.values)
    old = views.snapshot(sim)
    rows = [size - 1, 0, size - 1]
    selection = dict(env_ids=rows, body_ids=[1, 0, 1], joint_ids=[0, 0], slot_ids=[])
    first = old.read(**selection)
    for name, ids in selection.items():
        assert_array_equal(first[name], ids)
    for name in ('qpos', 'qvel'):
        assert_array_equal(first[name][:, :, 0], np.repeat(expected.expected[name][rows], 2, axis=1))
        assert_array_equal(first[name + '_adr'], 0)
    assert_array_equal(first['xpos'][:, 1], 0)
    for index in (0, 2):
        assert_array_equal(first['xpos'][:, index, 0], expected.expected['qpos'][rows, 0])
        assert_array_equal(first['cvel'][:, index, 3], expected.expected['qvel'][rows, 0])
    first['qpos'][0] = -99
    assert_array_equal(first['qpos'][2, 0], expected.expected['qpos'][-1])
    sim.step(3)
    views.write(sim, qpos=np.full((size, 1), -5, np.float32))
    views.publish(sim)
    assert_array_equal(views.snapshot(sim).read()['qpos'], -5)
    _check(expected, old.read())
    assert_array_equal(old.data.qpos, expected.expected['qpos'], strict=True)
    assert_array_equal(old.frame, 1)
    for field in (old.data.qpos, old.data.xpos, old.frame, old.generation, old.ready, old.committed):
        assert not field.flags.writeable
    with pytest.raises(IndexError):
        old.read(env_ids=[size])
    with pytest.raises(IndexError):
        old.read(body_ids=[-1])


def test_transfer_boundary(sim, monkeypatch):
    from neuron_sim.runtime import device as _device
    runtime, _ = _device._runtime()
    size = sim._data.nenv
    sim.step()
    views.snapshot(sim).read(env_ids=[0])

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host transfer')

    with monkeypatch.context() as guard:
        guard.setattr(runtime.NrtpyTensor, 'numpy', forbidden)
        guard.setattr(runtime.NrtpyTensor, 'from_numpy', forbidden)
        guard.setattr(_device, 'write', forbidden)
        sim.step(2)
        assert sim.accounting()['host_copies'] == 0
        before = views.snapshot(sim)
        views.publish(sim)
        after = views.snapshot(sim)
        for saved in (before, after):
            assert saved.read(env_ids=[])['time'].shape == (0,)
        report = sim.accounting()
        assert report['host_copies'] == 0
        assert report['totals']['bytes_in'] == report['totals']['bytes_out'] == 0
        assert report['host_segments'] == 0
        batches = (size + 127) // 128
        assert report['segments'][BINDING.segment]['calls'] == batches
    assert_array_equal(before.read(env_ids=[size - 1])['frame'], [3])
    report = sim.accounting()
    assert report['copies'] == {'in': 2, 'out': 2}
    assert report['segments'][BINDING.segment]['calls'] == batches + 1
    assert_array_equal(after.read(env_ids=[0])['frame'], [4])
    assert sim.accounting()['copies'] == {'in': 4, 'out': 4}


def test_wrong_device_address_detected(sim, monkeypatch):
    size = sim._data.nenv
    events = views_step_reference(size, np.float32)
    initial, expected = next(events), next(events)
    views.write(sim, **initial.values)
    saved = views.snapshot(sim)
    _check(expected, saved.read())
    original = views._Launch.upload

    def corrupt(launch, array, name):
        if name == 'env_ids':
            array = array.copy()
            array.flat[0] = 1
        return original(launch, array, name)

    monkeypatch.setattr(views._Launch, 'upload', corrupt)
    wrong = saved.read()
    assert wrong['env_ids'][0] == 1
    if size > 1:
        assert_array_equal(wrong['qpos'][0, 0], expected.expected['qpos'][1])
    with pytest.raises(AssertionError):
        _check(expected, wrong)


CAPABILITY = 'batch_views_step'


def reference(entry):
    velocity = entry['qvel'] + (entry['ctrl'] + entry['qfrc_applied']) / 64
    position = entry['qpos'] + velocity / 64
    time = entry['time'] + 1 / 64
    size = len(time)
    xpos = np.zeros((size, 2, 3), np.float32)
    xquat = np.zeros((size, 2, 4), np.float32)
    cvel = np.zeros((size, 2, 6), np.float32)
    xpos[:, 1, 0] = position[:, 0]
    xquat[:, :, 0] = 1
    cvel[:, 1, 3] = velocity[:, 0]
    values = np.column_stack((time, position, velocity, xpos.reshape(size, -1), xquat.reshape(size, -1),
                              cvel.reshape(size, -1)))
    header = np.zeros((size, 11), np.int32)
    frame = entry['view_header'][:, 4:8].astype('<u2').view('<i8') + 1
    header[:, 4:8] = frame.view('<u2')
    header[:, 8:10] = 1
    header[:, 10] = -1
    expected = dict(qpos=position, qvel=velocity, time=time, ctrl=entry['ctrl'], qfrc_applied=entry['qfrc_applied'],
                    view_values=values, view_header=header)
    return expected, {name: {'kind': 'exact' if name == 'view_header' else 'float'} for name in expected}


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(capability)
    nenv = 129
    model = loader.put_model(loader.compile_source(MJCF))
    extensions, initial = views.device_extensions(model, nenv)
    inputs = dict(next(batch_views_compare_frames(nenv)).values)
    rng = np.random.default_rng(seed)
    frames = [{}, {'ctrl': rng.integers(-128, 129, (nenv, 1)).astype(np.float32) / 64},
              {'qfrc_applied': -inputs['qfrc_applied']}]
    yield dict(capability=capability, name='slider_publication', source=MJCF, nenv=nenv, inputs=inputs,
               extensions=extensions, initial=initial, segments=[item.binding.segment for item in extensions],
               models={}, outputs=(*FIELDS, 'view_values', 'view_header'), reference=reference, frames=frames)


def _check_batch_views_step(event, actual):
    for name, expected in event.expected.items():
        np.testing.assert_array_equal(actual[name], expected, strict=True, err_msg=f'{event.kind}: {name}')


def _public(event, sim, saved):
    ids = event.env_ids
    match event.kind:
        case 'init':
            sim.write(**event.values)
            views.publish(sim)
        case 'write':
            sim.write(env_ids=ids, **event.values)
        case 'commit':
            views.write(sim, env_ids=ids, **event.values)
        case 'reset':
            views.reset(sim, env_ids=ids, **event.values)
        case 'publish':
            views.publish(sim)
        case 'save':
            saved[event.version] = views.snapshot(sim)
        case 'read':
            return sim.read(*FIELDS, env_ids=ids)
        case 'view':
            snapshot = views.snapshot(sim) if event.source is None else saved[event.source]
            return snapshot.read(env_ids=ids, joint_ids=event.joint_ids, body_ids=event.body_ids, slot_ids=())
        case _:
            pytest.fail(event.kind)


def _exchange(event, before, after):
    assert after['host_segments'] == before['host_segments'] == 0
    copies = {key: count - before['copies'][key] for key, count in after['copies'].items()}
    totals = {key: after['totals'][key] - before['totals'][key]
              for key in ('bytes_in', 'bytes_out', 'calls', 'seconds')}
    if event.transfer == 'none':
        assert copies == {'in': 0, 'out': 0}
    elif event.transfer == 'h2d':
        assert copies['in'] > 0 and copies['out'] == 0
    else:
        assert event.transfer == 'd2h' and copies['out'] > 0
        if event.kind == 'view':
            requests = len(event.env_ids) * max(1, len(event.joint_ids), len(event.body_ids))
            batches = (requests + 127) // 128
            assert copies['in'] == copies['out'] == 2 * batches
            assert totals['bytes_in'] == batches * 128 * 4 * 4
        else:
            assert copies['in'] == 0
    for direction in copies:
        assert bool(copies[direction]) == bool(totals['bytes_' + direction])
    instructions = {key: count - before['totals']['instructions'].get(key, 0)
                    for key, count in after['totals']['instructions'].items()}
    return dict(payload=event.transfer, copies=copies, instructions=instructions, **totals)


def replay(nenv, level):
    events = list(batch_views_compare_frames(nenv))
    sim = Sim(MJCF, nenv, device='trn', dtype=np.float32)
    sim.write(**events[0].values)
    views.enable(sim)
    sim.step(1)
    required = [item.binding.segment for item in views.device_extensions(sim._model, nenv)[0]]
    sim.reset()
    saved, retained, operations, samples = {}, [], [], []
    for event in events:
        record = dict(kind=event.kind, version=event.version, tick=event.tick, revision=event.revision)
        operations.append(record)
        before = sim.accounting()
        if event.kind == 'step':
            record['count'] = event.count
            if not event.count:
                sim.step(0)
                assert sim.accounting() == before
            for _ in range(event.count):
                sample = gate.measure(sim, nenv, required)
                assert sample['accounting']['host_copies'] == 0
                samples.append(sample)
            continue
        start = perf_counter()
        actual = _public(event, sim, saved)
        record['wall_seconds'] = perf_counter() - start
        record['public'] = _exchange(event, before, sim.accounting())
        if event.env_ids is not None:
            record['env_ids'] = event.env_ids
        if event.kind == 'view':
            record.update(source=event.source, joint_ids=event.joint_ids, body_ids=event.body_ids)
        if event.expected is not None:
            _check_batch_views_step(event, actual)
            retained.append((event, actual))
            record['checked_sha256'] = {name: gate.digest(actual[name]) for name in event.expected}
    for event, actual in retained:
        _check_batch_views_step(event, actual)
    return dict(level=level, nenv=nenv, device='trn', required_segments=required, operations=operations,
                resident_steps=samples), saved[0], events[2]


@pytest.fixture(scope='module', params=['compare_l3', 'compare_l4'])
def level(request):
    return request.param[-1]


@pytest.fixture(scope='module', params=[1, 7, 129])
def transaction(level, request, tmp_path_factory):
    try:
        result = replay(request.param, level)
        path = tmp_path_factory.mktemp('batch_views') / f'l{level}_{request.param}.json'
        path.write_text(json.dumps(result[0], allow_nan=False))
        yield result
    finally:
        launcher.set_recorder(None)


def test_public_transactions(transaction):
    record, _, _ = transaction
    assert len(record['resident_steps']) == 3
    assert [op['source'] for op in record['operations'][-3:]] == [0, 1, 4]


def test_reject_wrong_device_address(transaction, monkeypatch):
    _, saved, event = transaction
    upload = views._Launch.upload

    def corrupt(launch, array, name):
        if name == 'env_ids':
            array = array.copy()
            array.flat[0] = 1
        return upload(launch, array, name)

    monkeypatch.setattr(views._Launch, 'upload', corrupt)
    wrong = saved.read(env_ids=event.env_ids, slot_ids=())
    with pytest.raises(AssertionError, match='view: env_ids'):
        _check_batch_views_step(event, wrong)
