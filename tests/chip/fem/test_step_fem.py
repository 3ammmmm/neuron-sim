"""Public elastic FEM steps.

Public Trainium steps for the shared tetrahedral mesh.
"""

import base64
import zlib
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.fem.core import step_fem
from neuron_sim.sim import Sim
from neuron_sim.fem.core import fem_step_state as state
from tests.support.cases.fem_compare_frames import frames, replay
from tests.support import extension_case_runner as gate
from neuron_sim.runtime import launcher
from tests.support.cases.fem_cycle_reference import assemble, explicit
from tests.fem.core.test_fem_cycle_reference import _check as check_dense
from tests.fem.core.test_step_fem_behaviour import XML, _bits, _case, _check, _ratio, _replay

pytestmark = pytest.mark.chip

MODULE = 'tests.chip.fem.test_step_fem'
FIELDS = tuple(spec.name for spec in state.FIELDS)
SEGMENTS = ('fem_deform', 'fem_material', 'fem_reduce', 'fem_advance')
COUNTS = (1, 7, 129)


def _reference(mesh, entry):
    batch = state.FemData(len(entry['position']), np.float32, **{name: entry[name] for name in FIELDS})
    expected = replay(mesh, batch)
    values = {name: getattr(expected, name) for name in FIELDS}
    rules = {name: dict(kind='float' if name in state.BINDING.writes else 'exact') for name in FIELDS}
    return values, rules


def cases(capability, seed):
    if capability != 'fem':
        raise ValueError('expected fem')
    base = loader.put_model(loader.compile_source(XML))
    rng = np.random.default_rng(seed)
    for count in COUNTS:
        mesh, initial, sequence = frames(count)
        order = rng.permutation(count) if seed else np.arange(count)
        initial = initial.replace(**{name: getattr(initial, name)[order] for name in FIELDS})
        extensions, fields = step_fem.resident_extensions(base, mesh, initial)
        drives = []
        for frame in sequence:
            if frame.reset.any():
                break
            drives.append(dict(acceleration=frame.before.acceleration[order]))
        yield dict(name=f'shared_{count}', capability=capability, nenv=count, source=XML,
                   extensions=extensions, initial=fields, inputs=dict(acceleration=fields['acceleration']),
                   outputs=FIELDS, segments=SEGMENTS, frames=drives, reference=partial(_reference, mesh))


def _check_physics(mesh, entry, actual):
    fixed = entry['fixed']
    for name in state.MOTION:
        assert actual[name][fixed].tobytes() == entry[name][fixed].tobytes(), name
    np.testing.assert_array_equal(actual['reaction'][fixed], -actual['total_force'][fixed])
    driven = np.any(entry['acceleration'][:, mesh.tets] != 0, axis=(2, 3))
    np.testing.assert_array_equal(np.any(actual['element_load'] != 0, axis=(2, 3)), driven)
    np.testing.assert_array_equal(np.any(actual['nodal_load'] != 0, axis=(1, 2)), driven.any(axis=1))
    assert np.all(np.any(actual['internal_force'] != 0, axis=(1, 2)))
    for name in ('position', 'first_piola'):
        changed = (actual[name] != entry[name]).reshape(len(fixed), -1)
        assert changed.any(axis=1).all(), name
    local = actual['elastic_force'] + actual['viscous_force']
    shared = np.intersect1d(*mesh.tets)
    assert shared.size and np.any(actual['reaction'][fixed])
    for node in shared:
        elements, corners = np.where(mesh.tets == node)
        terms = local[:, elements, corners]
        np.testing.assert_array_equal(actual['internal_force'][:, node], terms.sum(axis=1))
        loads = actual['element_load'][:, elements, corners]
        np.testing.assert_array_equal(actual['nodal_load'][:, node], loads.sum(axis=1))
        assert np.any(terms != 0, axis=2).all()


def _encode(value):
    return base64.b64encode(zlib.compress(value.tobytes())).decode('ascii')


def _decode(sample):
    return {name: np.frombuffer(zlib.decompress(base64.b64decode(sample['outputs_zlib_base64'][name])),
                                dtype=check['dtype']).reshape(check['shape'])
            for name, check in sample['checks'].items()}


def _transfers(sim):
    report = sim.accounting()
    return {key: dict(copies=count, bytes=report['totals']['bytes_' + key])
            for key, count in report['copies'].items()}


def _record(seed):
    measure = gate.measure
    warm_up = gate.warm_up
    warmups = []

    def observe_warmup(case, *, snapshot):
        sim, allocations = warm_up(case, snapshot=snapshot)
        warmups.append(dict(initial={name: gate.digest(value) for name, value in snapshot.items()},
                            after={name: gate.digest(value) for name, value in sim.read(*FIELDS).items()}))
        return sim, allocations

    def observe(sim, nenv, required):
        before = _transfers(sim)
        sample = measure(sim, nenv, required)
        actual = sim.read(*FIELDS)
        sample['public_transfers'] = dict(before_step=before, output_read=_transfers(sim))
        sample['outputs_zlib_base64'] = {name: _encode(value) for name, value in actual.items()}
        return sample

    with patch.object(gate, 'warm_up', observe_warmup), patch.object(gate, 'measure', observe):
        report = gate.run('fem', MODULE, seed=seed)
    levels = (level for case in report['project_specific'].values() for level in case['levels'].values())
    for level, warmup in zip(levels, warmups, strict=True):
        level['warmup_sha256'] = warmup
    return report


@pytest.fixture(scope='module')
def live():
    return _record(19)


def _check_case(report, case):
    count = case['nenv']
    mesh, _, _ = frames(count)
    record = report['project_specific'][case['name']]
    assert record['nenv'] == count and record['device'] == 'trn'
    assert tuple(record['required_segments']) == SEGMENTS
    assert set(record['levels']) == {'3', '4'}
    for level in record['levels'].values():
        assert min(level['warmup_allocations'].values()) > 0
        previous = case['initial']
        assert len(level['frames']) == len(case['frames']) == 7
        warmup = level['warmup_sha256']
        first = level['frames'][0]
        assert warmup['initial']['position'] != warmup['after']['position']
        for name, digest in warmup['initial'].items():
            if name not in case['frames'][0]:
                assert first['entry_sha256'][name] == digest
        assert warmup['after'] == {name: check['actual_sha256'] for name, check in first['checks'].items()}
        for sample, drive in zip(level['frames'], case['frames'], strict=True):
            gate.check_step(sample, count, SEGMENTS)
            steps = sample['plan']['steps']
            batches = [min(128, count - start) for start in range(0, count, 128)]
            for segment, step in zip(SEGMENTS, steps[-len(SEGMENTS):], strict=True):
                assert step['segment'] == segment
                assert [(event['kernel'], event['nenv']) for event in step['launches']] == [
                    (segment, rows) for rows in batches]
            assert not sample['accounting']['host_copies'] and not sample['accounting']['host_segments']
            transfers = sample['public_transfers']
            assert min(transfers['before_step']['in'].values()) > 0
            assert min(transfers['output_read']['out'].values()) > 0
            assert not any(transfers['output_read']['in'].values())
            entry = previous | drive
            for name, value in entry.items():
                assert sample['entry_sha256'][name] == gate.digest(value)
            actual = _decode(sample)
            reference, rules = case['reference'](entry)
            assert gate.compare(actual, reference, rules, count) == sample['checks']
            _check_physics(mesh, entry, actual)
            previous = actual


@pytest.mark.parametrize('count', COUNTS)
def test_live_compare(live, count):
    _check_case(live, next(case for case in cases('fem', live['seed']) if case['nenv'] == count))


@pytest.mark.parametrize('count', COUNTS)
def test_selective_restart(count):
    mesh, initial, sequence = frames(count)
    sim = Sim(XML, nenv=count, device='trn')
    step_fem.enable(sim, mesh, initial)
    start = previous = sim.read(*FIELDS)
    for frame in sequence:
        if frame.reset.any():
            sim.reset(env_ids=np.flatnonzero(frame.reset))
        step_fem.set_acceleration(sim, frame.before.acceleration)
        entry = sim.read(*FIELDS)
        for name in FIELDS:
            expected = previous[name].copy()
            expected[frame.reset] = start[name][frame.reset]
            if name == 'acceleration':
                expected = frame.before.acceleration
            assert entry[name].tobytes() == expected.tobytes(), name
        sim.step()
        previous = sim.read(*FIELDS)
        gate.compare(previous, *_reference(mesh, entry), count)
        _check_physics(mesh, entry, previous)


@pytest.mark.parametrize('fault', ['omit_corner', 'stale', 'fixed', 'tail', 'drop_load'])
def test_reject_fault(live, fault):
    first, second = live['project_specific']['shared_129']['levels']['3']['frames'][:2]
    entry = _decode(first)
    actual = {name: value.copy() for name, value in _decode(second).items()}
    mesh, _, _ = frames(129)
    entry['acceleration'] = actual['acceleration']
    _check_physics(mesh, entry, actual)
    if fault == 'omit_corner':
        node = np.intersect1d(*mesh.tets)[0]
        elements, corners = np.where(mesh.tets == node)
        local = actual['elastic_force'] + actual['viscous_force']
        actual['internal_force'][:, node] = local[:, elements[0], corners[0]]
    elif fault == 'drop_load':
        row = np.flatnonzero(np.any(entry['acceleration'], axis=(1, 2)))[0]
        actual['element_load'][row] = 0
        actual['nodal_load'][row] = 0
    elif fault == 'fixed':
        actual['position'][0, 3, 0] += 1e-8
    elif fault == 'stale':
        actual['first_piola'] = entry['first_piola']
    else:
        actual['position'][-1] = actual['position'][0]
    if fault in ('fixed', 'omit_corner', 'drop_load'):
        with pytest.raises(AssertionError):
            _check_physics(mesh, entry, actual)
    else:
        with pytest.raises(ValueError, match='error/bound'):
            gate.compare(actual, *_reference(mesh, entry), 129)


LEAVES = ('fem_deform', 'fem_material', 'fem_reduce', 'fem_advance')


def _read(sim, count):
    return state.FemData(count, np.float32, **sim.read(*FIELDS))


@pytest.fixture(scope='module', params=[1, 7, 129])
def resident(request):
    count = request.param
    mesh, initial = _case(count)
    if count == 129:
        initial.valid[-1] = True
        initial.acceleration[-1, :, 0] = 3
    sim = Sim(XML, count, 'trn')
    step_fem.enable(sim, mesh, initial)
    assert sim.accounting()['copies']['in'] > 0
    actual = _read(sim, count)
    for name in FIELDS:
        expected = getattr(initial, name)
        _bits(getattr(actual, name), expected.astype(np.int32) if name == 'env_id' else expected, name)
    sim.forward()
    assert not any(record['segment'] in LEAVES for record in launcher.last_run()['steps'])
    sim.step(0)
    after = _read(sim, count)
    for name in FIELDS:
        _bits(getattr(after, name), getattr(actual, name), name)
    return sim, mesh, actual


@pytest.fixture
def case(resident):
    sim, mesh, initial = resident
    sim.reset(qvel=np.ones((initial.nenv, 1), np.float32))
    return sim, mesh, initial


def _step(sim, count, steps=1):
    from neuron_sim.runtime import conv as _conv
    sim.step(steps)
    run = launcher.last_run()
    assert run['device'] == 'trn' and run['execution'] == 'chip'
    records = [record for record in run['steps'] if record['segment'] in LEAVES]
    assert [record['segment'] for record in records] == list(LEAVES) * steps
    batches = [min(128, count - start) for start in range(0, count, 128)]
    for record in records:
        assert not record['uploads'] and not record['bytes_in']
        assert [launch['nenv'] for launch in record['launches']] == batches
        for launch in record['launches']:
            assert launch['kernel'] == record['segment'] and launch['executed'] == 'chip'
            assert 0 < launch['sbuf_peak'] <= _conv.CAPACITY
            assert launch['seconds'] > 0 and sum(launch['instructions'].values()) > 0
    report = sim.accounting()
    assert report['host_copies'] == report['host_segments'] == 0
    for name in LEAVES:
        assert report['segments'][name]['devices']['trn']['calls'] == len(batches) * steps
    actual = _read(sim, count)
    assert sim.accounting()['copies']['out'] > 0
    return actual


def test_load_release(case):
    sim, mesh, initial = case
    material = [getattr(mesh, name)[mesh.material_index] for name in state.ELASTIC]
    dense = assemble(mesh.reference, mesh.tets, np.stack([*material, initial.density[0]]), initial.valid)
    before = independent = initial
    for frame in range(4):
        if frame == 2:
            load = np.zeros_like(initial.acceleration)
            step_fem.set_acceleration(sim, load)
            load.fill(99)
            independent = independent.replace(acceleration=np.zeros_like(load))
            current = _read(sim, initial.nenv)
            for name in FIELDS:
                expected = independent if name == 'acceleration' else before
                _bits(getattr(current, name), getattr(expected, name), name)
            before = current
        actual = _step(sim, initial.nenv)
        _check(mesh, before, actual, False)
        expected = explicit(dense, before.position.astype(float), before.velocity.astype(float),
                            before.acceleration, before.valid, before.fixed, float(before.dt[0, 0]))
        for name in ('strain', 'position', 'velocity', 'reaction'):
            check_dense(name, getattr(actual, name), getattr(expected, name), np.float32)
        check_dense('internal_force', actual.internal_force, expected.rows.sum(axis=1), np.float32)
        check_dense('nodal_load', actual.nodal_load, expected.load, np.float32)
        independent = _replay(mesh, independent, False)
        _ratio(actual, independent, state.BINDING.writes)
        assert_array_equal(actual.nodal_mass[0], [2, 3, 2, 3, 1, 1])
        assert_array_equal(actual.nodal_load[0, [1, 3], 2], -6 if frame < 2 else 0)
        local = actual.elastic_force + actual.viscous_force
        assert_array_equal(actual.internal_force[:, 3], local[:, 0, 0] + local[:, 1, 2])
        assert np.any(actual.internal_force[0, 1]) and np.any(actual.position[0] != before.position[0])
        assert np.any(actual.first_piola[0] != before.first_piola[0])
        before = actual
    for value in sim.read('time', 'qpos').values():
        assert_array_equal(value, 4 / 64)


def test_switch_and_hold(case):
    sim, mesh, initial = case
    before = initial
    for valid in (initial.valid, ~initial.valid, initial.valid):
        sim.write(valid=valid, dt=np.zeros_like(initial.dt))
        before = before.replace(valid=valid, dt=np.zeros_like(initial.dt))
        actual = _step(sim, initial.nenv)
        _check(mesh, before, actual, False)
        before = actual


def test_two_steps_without_readback(case):
    sim, mesh, initial = case
    first = _step(sim, initial.nenv)
    _check(mesh, initial, first, False)
    second = _step(sim, initial.nenv)
    _check(mesh, first, second, False)
    sim.reset()
    combined = _step(sim, initial.nenv, 2)
    for name in FIELDS:
        _bits(getattr(combined, name), getattr(second, name), name)


@pytest.mark.parametrize('fault', ['stale', 'fixed', 'omit'])
def test_detect_fault(case, fault):
    sim, mesh, initial = case
    first = _step(sim, initial.nenv)
    actual = _step(sim, initial.nenv)
    _check(mesh, first, actual, False)
    if fault == 'stale':
        actual = actual.replace(first_piola=first.first_piola)
    elif fault == 'fixed':
        actual.position[0, 3, 0] += 1e-8
    else:
        actual.internal_force[0, 1] = actual.elastic_force[0, 0, 1] + actual.viscous_force[0, 0, 1]
    with pytest.raises(AssertionError):
        _check(mesh, first, actual, False)
