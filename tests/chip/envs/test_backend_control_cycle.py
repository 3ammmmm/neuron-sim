"""Continuous chip frames and caller-owned control cursors across physical archives."""

import json
from importlib import import_module
from itertools import count
from time import perf_counter

import numpy as np
import pytest

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.io.state import step_batch_views
from neuron_sim.envs.interface_step_identity import InterfaceStepIdentity
from neuron_sim.envs.backend_control_cycle import BackendControlCycle
from neuron_sim.envs.backend_scene_publication import BackendScenePublication
from neuron_sim.sim import Sim, device_code
from tests.support.cases import control_restart as restart
from tests.chip.rigid.test_dynamics_query import observed
from tests.envs import test_decimation_checkpoint_reference as reference
from tests.envs import test_backend_scene_publication as sliders
from tests.support.extension_case_runner import warm_up

pytestmark = pytest.mark.chip

SCENARIOS = ((3, 1, 1), (5, 2, 7), (4, 3, 129))
INTERFACES = (restart.GymBatch, restart.Scene, restart.JointBackend)
SEGMENTS = ('integrate_euler', 'check_state')


def _reference(entry):
    expected = reference.decimation_reference(entry, entry['ctrl'], np.ones(len(entry['time']), int), 1)
    return ({key: expected[key][0] for key in reference.FIELDS},
            {key: dict(kind='exact') for key in reference.FIELDS})


def cases(capability, seed):
    assert capability == 'control_checkpoint'
    for period, cut, size in SCENARIOS:
        case = next(item for item in restart.restart_cases(restart.GymBatch, period, size, seed) if item.cut == cut)
        frames = [dict(ctrl=case.actions[:, [tick // period]]) if tick % period == 0 else {}
                  for tick in range(period + 2)]
        yield dict(name=f'hold_{period}_{size}', capability=capability, source=reference.MODEL,
                   nenv=size, inputs=case.initial, frames=frames, segments=SEGMENTS,
                   models={'integrate_euler': 'quadratic_frictionloss'},
                   reference=_reference, outputs=reference.FIELDS)


def _resources(sim, steps):
    plan = launcher.last_run()
    report = sim.accounting()
    assert plan['device'] == 'trn' and plan['execution'] == 'chip' and plan['nstep'] == steps
    assert report['total_segments'] == report['device_segments'] > 0
    assert all(event['executed'] == 'chip' for step in plan['steps'] for event in step['launches'])
    if steps:
        assert set(SEGMENTS) <= {step['segment'] for step in plan['steps'] if step['launches']}
    totals = report['totals']
    assert totals['seconds'] > 0 and 0 < totals['sbuf_peak'] <= 212984
    assert sum(totals['instructions'].values()) > 0
    return dict(launches=report['total_segments'], copies=report['copies'], **totals)


@pytest.fixture
def records(monkeypatch):
    samples = []
    step = Sim.step

    def measured(sim, n=1):
        assert n == 1
        start = perf_counter()
        _, traffic = observed(sim, lambda: step(sim, n), resets=True)
        elapsed = perf_counter() - start
        assert not traffic
        samples.append(dict(wall_seconds_with_probe=elapsed, **_resources(sim, 1)))

    monkeypatch.setattr(Sim, 'step', measured)
    return samples


def _archive_probe(monkeypatch):
    record = {}

    def save(sim, path):
        _, traffic = observed(sim, lambda: archive.save_state(sim, path))
        assert traffic and all(event[0] == 'out' for event in traffic)
        record.update(save_reads=len(traffic), save_bytes=sum(event[-1] for event in traffic))

    def restore(sim, path):
        start = perf_counter()
        _, traffic = observed(sim, lambda: archive.restore_state(sim, path), resets=True)
        assert traffic and all(event[0] == 'in' for event in traffic)
        record.update(restore_seconds=perf_counter() - start, forward=_resources(sim, 0))

    monkeypatch.setattr(restart, 'save_state', save)
    monkeypatch.setattr(restart, 'restore_state', restore)
    return record


def _case(interface, period, cut, size):
    return next(item for item in restart.restart_cases(interface, period, size) if item.cut == cut)


@pytest.fixture(scope='module')
def batches():
    return {}


@pytest.fixture
def batch(size, interface, batches, monkeypatch):
    if size not in batches:
        spec = next(case for case in cases('control_checkpoint', 0) if case['nenv'] == size)
        batches[size] = warm_up(spec)
    sim, allocations = batches[size]

    class Fresh(Sim):
        """Stands in for Sim in the interface module: returns the warmed batch, reset, and stays a Sim class for
        the interfaces' isinstance checks. __new__ returns an object that is not a Fresh, so __init__ is skipped."""

        def __new__(cls, source, nenv=1, device='cpu', *args, **kwargs):
            assert device_code(device) == 'trn' and nenv == size
            sim.reset()
            return sim

    monkeypatch.setattr(import_module(interface.__module__), 'Sim', Fresh)
    return allocations


@pytest.mark.parametrize('level', [3, 4])
@pytest.mark.parametrize('period,cut,size', SCENARIOS)
@pytest.mark.parametrize('interface', INTERFACES)
def test_restart(interface, period, cut, size, level, tmp_path, batch, records, monkeypatch, record_property):
    case = _case(interface, period, cut, size)
    boundary = _archive_probe(monkeypatch)
    trace = restart.run_restart(case, tmp_path / 'state', device='trn')
    peak = restart.check_restart(case, trace)
    assert peak == 0 and len(records) == 2 * case.steps - cut
    original = [event for event in trace if event['op'] == 'original']
    resumed = [event for event in trace if event['op'] == 'resumed']
    for live, replay in zip(original[cut:], resumed, strict=True):
        for key in live.keys() - {'op', 'elapsed'}:
            np.testing.assert_array_equal(live[key], replay[key], strict=True, err_msg=key)
    for sample, event in zip(records, original + resumed, strict=True):
        sample.update(branch=event['op'], tick=event['tick'], action=event['action_id'], remaining=event['remaining'])
    result = dict(interface=interface.__name__, level=level, period=period, cut=cut, nenv=size,
                  peak_absolute_error=peak, warmup=batch, boundary=boundary, steps=records)
    record_property('restart', json.dumps(result, allow_nan=False))


@pytest.mark.parametrize('fault,key', [('consume', 'act'), ('skip', 'time'), ('refresh', 'before_refresh')])
@pytest.mark.parametrize('interface,size', [(restart.JointBackend, 7)])
def test_faulty_resume(fault, key, interface, size, batch, tmp_path, monkeypatch):
    case = _case(interface, 5, 2, size)
    step = restart.JointBackend.step
    advance = restart._advance
    ticks = 0

    def faulty_step(api):
        nonlocal ticks
        ticks += 1
        if ticks != case.steps + 1 or fault != 'skip':
            step(api)
        if ticks == case.steps + 1 and fault == 'refresh':
            api.refresh()

    def faulty_advance(api, cursor, scenario):
        if ticks == case.steps and fault == 'consume':
            cursor.remaining = 0
        return advance(api, cursor, scenario)

    monkeypatch.setattr(restart.JointBackend, 'step', faulty_step)
    monkeypatch.setattr(restart, '_advance', faulty_advance)
    trace = restart.run_restart(case, tmp_path / 'state', device='trn')
    with pytest.raises(AssertionError, match=f'resumed {case.cut + 1} {key}'):
        restart.check_restart(case, trace)


def _shared_step(sim, driver, reader, sequence, tick, speed):
    receipt = driver.advance(reader.request(sequence))
    order = np.r_[len(speed) - 1, 0, len(speed) - 1]
    detached = reader.read(receipt, 'qpos', 'time')
    clock = np.full(len(speed), tick * sliders.DT, np.float32)
    position = np.column_stack((speed, -2 * speed)) * clock[:, None]
    np.testing.assert_array_equal(detached['qpos'], position, strict=True)
    detached['qpos'].fill(-1)
    shared = driver.read(receipt, 'qpos', 'time', env_ids=order)
    np.testing.assert_array_equal(shared['qpos'], position[order], strict=True)
    np.testing.assert_array_equal(shared['time'], clock[order], strict=True)
    return step_batch_views.snapshot(sim)


@pytest.fixture(scope='module')
def pair():
    sim = Sim(sliders.MODEL, 7, device='trn')
    step_batch_views.enable(sim)
    sim.step()
    return sim, count(1)


@pytest.mark.parametrize('level', [3, 4])
def test_shared_publication(level, pair, tmp_path, records, record_property):
    sim, sequence = pair
    size, cut = 7, 2
    ids = np.arange(size)
    speed = (ids + 1).astype(np.float32)
    periods = 3 + ids % 3
    step_extension.reset(sim, qvel=np.column_stack((speed, -2 * speed)))
    step_batch_views.publish(sim)
    initial = step_batch_views.snapshot(sim)
    driver, reader = InterfaceStepIdentity(sim), InterfaceStepIdentity(sim)
    path = tmp_path / 'pair'
    history = {}
    saved = checkpoint = None
    for branch, start in [('original', 1), ('resumed', cut + 1)]:
        scene = BackendScenePublication(initial, sliders.ENTITIES)
        cycle = BackendControlCycle(size, periods)
        if branch == 'resumed':
            archive.restore_state(sim, path)
            cycle.restore_state(saved)
            restored = step_batch_views.snapshot(sim)
            np.testing.assert_array_equal(restored.frame, initial.frame + cut)
            np.testing.assert_array_equal(restored.data.qpos, checkpoint.data.qpos, strict=True)
        for tick in range(start, 11):
            due = cycle.due
            submission = cycle.begin_step((tick - 1) // periods[due])
            np.testing.assert_array_equal(submission.action_ids, (tick - 1) // periods)
            physical = _shared_step(sim, driver, reader, next(sequence), tick, speed)
            np.testing.assert_array_equal(physical.frame, initial.frame + tick)
            selection = cycle.finish_step()
            rows = np.flatnonzero(tick % periods == 0)
            views = sliders._views(physical, rows)
            tags = dict(generation=initial.generation, frame=initial.frame + tick)
            if branch == 'resumed' and tick == cut + 1:
                bad = sliders._views(physical, rows)
                bad['left']['qpos'][-1, 0, 0] += 1
                before = scene.read()
                with pytest.raises(ValueError, match='left: snapshot mismatch for qpos'):
                    scene.publish(physical, selection, views=bad, **tags)
                np.testing.assert_array_equal(scene.read().values, before.values, strict=True)
            scene.publish(physical, selection, views=views, **tags)
            result = scene.read()
            expected = tick - tick % periods
            clock = expected.astype(np.float32) * sliders.DT
            values = np.column_stack((-2 * speed, clock, -2 * speed * clock, speed * clock, speed))
            np.testing.assert_array_equal(result.frame, initial.frame + expected, strict=True)
            np.testing.assert_array_equal(result.committed, expected == tick, strict=True)
            np.testing.assert_array_equal(result.values, values, strict=True)
            assert result.valid.all()
            records[-1].update(branch=branch, tick=tick, published=result.frame.tolist())
            if branch == 'original':
                history[tick] = result
                if tick == cut:
                    archive.save_state(sim, path)
                    saved, checkpoint = cycle.export_state(), physical
            else:
                np.testing.assert_array_equal(result.values, history[tick].values, strict=True)
    np.testing.assert_array_equal(checkpoint.data.qpos, np.column_stack((speed, -2 * speed)) * (cut * sliders.DT))
    record_property('shared', json.dumps(dict(level=level, nenv=size, cut=cut, periods=periods.tolist(),
                                              steps=records), allow_nan=False))
