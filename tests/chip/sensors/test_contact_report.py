"""Check the public query separately from the timed resident advance."""

from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.sensors.contact.contact_report.host import contact_report
from neuron_sim.sim import Sim
from neuron_sim.sensors.contact.contact_report.static import BINDING
from tests.support.cases import contact_report_capability as case
from tests.sensors.contact.test_contact_report import check
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

REQUIRED = ('contact_assemble', 'constraint_assemble', 'solve_cg', 'cg_iteration', 'contact_report')


def observe_query(sim, **options):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.contact.contact_report.kernel import build

    runtime, session = _device._runtime()
    read = runtime.NrtpyTensor.numpy
    execute = type(session).execute
    reads, times = {}, []

    def observed(tensor):
        assert tensor.name not in reads
        array = read(tensor)
        reads[tensor.name] = array.nbytes
        return array

    def timed(owner, *args, **kwargs):
        start = perf_counter()
        result = execute(owner, *args, **kwargs)
        times.append(perf_counter() - start)
        return result

    with patch.object(runtime.NrtpyTensor, 'numpy', observed), patch.object(type(session), 'execute', timed), \
            patch.object(_device, '_upload_batch', side_effect=AssertionError('query uploaded state')):
        start = perf_counter()
        report = contact_report(sim._model, sim._data, **options)
        elapsed = perf_counter() - start
    kernel = build(sim._model, **options)
    assert reads == {name: 128 * value[0].nbytes for name, value in vars(report).items()}
    assert len(times) == 1 and 0 < times[0] <= elapsed
    assert 0 < kernel.sbuf_allocated <= 212984
    return report, dict(read_bytes=reads, execute_seconds=times, wall_seconds=elapsed,
                        sbuf_allocated=kernel.sbuf_allocated, instructions=dict(kernel.instructions),
                        hashes={name: gate.digest(value) for name, value in vars(report).items()})


def validate(entry, actual):
    expected, rules = case.reference(entry)
    checks = gate.compare({name: actual[name] for name in rules}, expected, rules, len(entry['time']))
    for result in case.score(level='3', frame=0, entry=entry, actual=actual):
        rows = result.result.results if result.source == case.MATCH else result.result
        assert all(row.ok for row in rows), [row.line() for row in rows]
    return checks


def reset_and_truncate(sim):
    sim.reset(**case.inputs(0))
    entry = sim.read(*case.ENTRY)
    gate.measure(sim, len(entry['time']), REQUIRED)
    source, states = case.replay(entry)
    refs = case.records(source, sim._model, states, np.float32)
    ids = (2, 0, 1)
    report, record = observe_query(sim, capacity=1, geom_ids=ids)
    record['max_ratio'] = float(check(report, refs, ids, 1, np.float32))
    assert (report.overflow > 0).any()
    assert any(len(frame) == 2 and frame[0][-1] == frame[1][-1] for frame in refs)
    selected = np.array([env for env, frame in enumerate(refs) if len(frame) == 2][::2])
    sim.reset(env_ids=selected, qpos=np.full((len(selected), 2), .25, np.float32))
    after, reset = observe_query(sim, capacity=1, geom_ids=ids)
    for env in selected:
        refs[env] = {}
    reset['max_ratio'] = float(check(after, refs, ids, 1, np.float32))
    keep = np.delete(np.arange(len(refs)), selected)
    for name, value in vars(after).items():
        np.testing.assert_array_equal(value[keep], getattr(report, name)[keep])
    entry = sim.read(*case.ENTRY)
    gate.measure(sim, len(refs), REQUIRED)
    validate(entry, sim.read(*case.FIELDS))
    return dict(truncated=record, reset=reset, selected=selected.tolist(), slots=report.slot.tolist())


def collect():
    warm_up, measure = gate.warm_up, gate.measure
    frames, warm, owners = [], [], []

    def heated(*args, **kwargs):
        sim, allocations = warm_up(*args, **kwargs)
        warm.append(sim.read(*case.ENTRY, *BINDING.writes))
        owners[:] = [sim]
        return sim, allocations

    def observed(sim, nenv, required):
        entry = sim.read(*case.ENTRY)
        sample = measure(sim, nenv, required)
        gate.check_step(sample, nenv, REQUIRED)
        report, sample['query'] = observe_query(sim)
        actual = sim.read(*case.FIELDS)
        for name, value in vars(report).items():
            np.testing.assert_array_equal(value, actual[name])
        env, rank = np.nonzero(report.slot >= 0)
        slot = report.slot[env, rank]
        np.testing.assert_array_equal(report.geom[env, rank], actual['contact_geom'][env, slot])
        np.testing.assert_array_equal(report.pos[env, rank], actual['contact_pos'][env, slot])
        np.testing.assert_array_equal(report.normal[env, rank], actual['contact_frame'][env, slot, 0])
        if not np.any(entry['time']):
            first = sim.read(*case.ENTRY, *BINDING.writes)
            assert np.all(first['time'] > entry['time'])
            for name, value in first.items():
                np.testing.assert_array_equal(value, warm[-1][name])
            sample['warm_exit'] = {name: gate.digest(value) for name, value in warm[-1].items()}
        sample['slots'] = report.slot.tolist()
        frames.append((entry, actual))
        return sample

    try:
        with patch.object(gate, 'warm_up', heated), patch.object(gate, 'measure', observed):
            report = gate.run(BINDING.segment, case.__name__)
        report['partial_reset'] = reset_and_truncate(owners[-1])
        return report, frames
    finally:
        launcher.set_recorder(None)


def audit(report):
    record = report['project_specific']['two_sliders']
    assert record['scores']['ok'] and not record['scores']['failures']
    assert set(record['levels']) == {'3', '4'}
    for level in record['levels'].values():
        assert min(level['warmup_allocations'].values()) > 0
        frames = level['frames']
        assert len(frames) == 5
        for name in BINDING.writes:
            assert frames[0]['warm_exit'][name] == frames[0]['actual_sha256'][name]
        for sample in frames:
            gate.check_step(sample, record['nenv'], REQUIRED)
            assert not sample['accounting']['host_copies']
            query = sample['query']
            assert 0 < query['sbuf_allocated'] <= 212984 and sum(query['instructions'].values()) > 0
            assert set(query['read_bytes']) == set(BINDING.writes) and min(query['read_bytes'].values()) > 0
            assert 0 < sum(query['execute_seconds']) <= query['wall_seconds']
            for name in BINDING.writes:
                assert query['hashes'][name] == sample['actual_sha256'][name]
        slots = np.array([sample['slots'] for sample in frames])
        counts = (slots >= 0).sum(axis=2)
        assert (np.diff(counts, axis=0) > 0).any() and (np.diff(counts, axis=0) < 0).any()
        assert ((slots[:-1, :, 1] == 1) & (slots[1:, :, 0] == 1)).any()
    assert report['partial_reset']['selected']


def test_chip():
    report, frames = collect()
    audit(report)
    for entry, actual in frames:
        validate(entry, actual)
        assert np.any((actual['force'][:, :, 2] > 0).all(axis=1))
    for fault in FAULTS:
        reject(frames, fault)


FAULTS = ('old_frame', 'wrong_row', 'other_environment')


def reject(frames, fault):
    entry, actual = deepcopy(frames[int(fault == 'old_frame')])
    if fault == 'old_frame':
        actual.update({name: frames[0][1][name] for name in BINDING.writes})
    elif fault == 'wrong_row':
        actual['efc_force'] = actual['efc_force'][:, ::-1]
    else:
        actual['net_force'] = np.roll(actual['net_force'], 1, axis=0)
    with pytest.raises((AssertionError, ValueError)):
        validate(entry, actual)


@pytest.mark.parametrize('fault', FAULTS)
def test_corruption(fault):
    batch = case.inputs(19)
    sim = Sim(case.XML, len(batch['qpos']))
    sim.write(**batch)
    frames = []
    for _ in range(2):
        entry = sim.read(*case.ENTRY)
        sim.step()
        actual = sim.read(*case.CONTACT, *case.SOLVE, 'efc_active') | vars(contact_report(sim._model, sim._data))
        validate(entry, actual)
        frames.append((entry, actual))
    reject(frames, fault)


@pytest.mark.parametrize('limit', [1, 2])
def test_float64(limit):
    batch = case.inputs(19, np.float64)
    sim = Sim(case.XML, len(batch['qpos']), dtype=np.float64)
    sim.write(**batch)
    for _ in range(5):
        source, states = case.replay(sim.read(*case.ENTRY))
        sim.step()
        matched = case.match(source, states, sim.read(*case.CONTACT), np.float64)
        assert all(row.ok for row in matched.results)
        report = contact_report(sim._model, sim._data, capacity=limit)
        refs = case.records(source, sim._model, states, np.float64)
        check(report, refs, (0, 1, 2), limit, np.float64)
