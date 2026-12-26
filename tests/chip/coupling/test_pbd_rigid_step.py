"""Shared-endpoint resident replay across a public Sim checkpoint."""

import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from neuron_sim.io.checkpoint.checkpoint_branch_ownership import check_branch_ownership, restore_branches
from neuron_sim.io.checkpoint.checkpoint_step_extension import save_state
from tests.support.cases import pbd_restart as restart
from tests.support.cases import pbd_rigid_sequence as sequence
from tests.chip.io.test_checkpoint_branch_ownership import _trace
from tests.chip.coupling.test_pbd_rigid_ports import _outputs, _ports, _rigid
from tests.chip.rigid.test_dynamics_query import observed
from tests.coupling.pbd_rigid.test_pbd_rigid_reorder_checkpoint_step import _equal_rows, _snapshot
from tests.coupling.pbd_rigid.test_pbd_rigid import _solve
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

CAPABILITY = 'pbd_rigid_checkpoint'
EXACT = {'time', 'pr_active', 'pr_claimed_slot', 'pr_distance_claimed_slot', 'pr_distance_old_valid',
         'pr_previous_multiplier', 'xfrc_applied'}


def _history(data, frame, entry):
    if not frame:
        return None, None
    edges, links = sequence.topology(data, frame - 1)
    valid = edges['constraint_valid']
    distance = restart.FrameHistory(edges['timestep'], np.broadcast_to(edges['constraint_id'], valid.shape),
                                    edges['endpoints'], edges['rest_length'], edges['compliance'], valid,
                                    entry['pr_distance_old_multiplier'][..., 0])
    nodes = links['node_id'][links['bindings']]
    weights = np.take_along_axis(links['weights'], nodes.argsort(1)[None], axis=2)
    history = restart.History(links['link_id'], links['generation'], np.sort(nodes, axis=1),
                              links['rigid_id'][links['body_id']], weights, links['local_anchor'],
                              links['compliance'], valid, entry['pr_multiplier'])
    return distance, history


def _target(data, frame, entry):
    edges, links = sequence.topology(data, frame)
    prior, old = _history(data, frame, entry)
    pose, speed = entry['qpos'][:, None], entry['qvel'][:, None]
    motion = dict(position=entry['pr_position'], velocity=entry['pr_velocity'], xpos=pose[..., :3],
                  xquat=pose[..., 3:], body_velocity=speed[..., :3], omega=speed[..., 3:])
    distance = restart.distance_reference(dict(edges, position=motion['position'], velocity=motion['velocity'],
                                               history=prior, warm_start=True))
    joint = restart.joint_input(restart.State(motion), dict(links, history=old), distance.position)
    result = restart.joint_reference(joint)
    shifts = result['translation'].reshape(len(pose), -1, 3)
    offset = joint['predicted_xpos'] - motion['xpos'] + shifts.cumsum(1) - shifts
    impulse = result['impulse']
    moments = result['angular_impulse'] + np.cross(offset.reshape(impulse.shape), impulse)
    linear, angular = impulse.sum(1), moments.sum(1)
    total, torque = linear.sum(1, keepdims=True), angular.sum(1, keepdims=True)
    row = dict(result, distance_slot=distance.claimed_slot, distance_seed=distance.initial_multiplier,
               distance_valid=distance.history.valid, distance_multiplier=distance.history.multiplier,
               link_impulse=linear, link_angular_impulse=angular, body_impulse=total, angular_impulse=torque,
               xfrc_applied=np.concatenate((total, torque), -1) / edges['timestep'])
    expected = _outputs(row)
    expected.update(time=entry['time'] + edges['timestep'], xfrc_applied=np.zeros((len(pose), 2, 6), np.float32),
                    pr_distance_projected_position=distance.position, pr_rigid_anchor=result['rigid_anchor'])
    for sweep in range(sequence.ROUNDS):
        for name in ('correction', 'translation', 'rotation'):
            expected[f'pr_{name}_{sweep}'] = result[name][:, sweep].reshape(len(pose), len(links['link_id']), -1)
    return {key: value.astype(np.float32) if value.dtype.kind == 'f' else value
            for key, value in expected.items()}, result


def _case(count, seed):
    data = sequence.inputs(count, seed)
    data['selected'].fill(1)
    data['reset'].fill(0)
    data['enabled'][:, 2, 0] = 1
    data['generation'][:, 2:, 0] = 1
    item, initial = pbd_rigid_step.resident_extension(*_ports(data, 0))
    frames = [pbd_rigid_step.resident_inputs(item.runner, *_ports(data, index)) for index in range(4)]
    assert all(set(item.binding.writes).isdisjoint(frame) for frame in frames)

    def reference(entry):
        index = int(entry['time'][0] / data_step)
        expected, _ = _target(data, index, entry)
        return expected, {key: dict(kind='exact' if key in EXACT else 'float') for key in expected}

    data_step = sequence.topology(data, 0)[0]['timestep']
    inputs = _rigid(data)
    first, _ = reference(dict(initial, **inputs, time=np.zeros(count, np.float32)))
    return dict(name=f'shared_restart_{count}', capability=CAPABILITY, source=sequence.SOURCE, nenv=count,
                inputs=inputs, extensions=(item,), initial=initial, frames=frames, data=data,
                segments=(item.binding.segment, 'pbd_rigid_hold', 'pbd_rigid_clear', 'pbd_rigid_exchange_sweep',
                          'pbd_rigid_reaction'),
                models={}, outputs=tuple(first), reference=reference)


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(CAPABILITY)
    yield _case(7, seed)


def _check_launches(case):
    item, = case['extensions']
    segment, = (step for step in launcher.last_run()['steps'] if step['segment'] == item.binding.segment)
    assert segment['uploads'] == segment['bytes_in'] == 0
    calls = defaultdict(list)
    for event in segment['launches']:
        assert event['executed'] == 'chip' and event['seconds'] > 0
        assert 0 < event['sbuf_peak'] <= 212984 and sum(event['instructions'].values()) > 0
        calls[event['path']].append(event['nenv'])
    count = case['nenv']
    batches = [min(count - start, 128) for start in range(0, count, 128)]
    for stage in item.runner.plan.steps:
        assert calls['exchange/' + stage.name] == batches
    if count % 128:
        for name in item.binding.writes:
            assert calls[f'commit/{name}/0'] == [count % 128]


def _advance(sim, case, index, order, *, fresh=False):
    sim.write(**{name: values[order] for name, values in case['frames'][index].items()})
    entry = {name: values[order] for name, values in _snapshot(sim).items()}
    expected, rules = case['reference'](entry)
    if fresh or case['nenv'] > 128:
        start = perf_counter()
        _, traffic = observed(sim, sim.step, resets=True)
        elapsed = perf_counter() - start
        assert not traffic
        trace = _trace(sim, 1)
        launches = sim.accounting()['launches']
        names = {step['segment'] for step in launcher.last_run()['steps']}
        assert set(case['segments']) <= names | {event['kernel'] for event in launches}
        record = dict(wall_seconds=elapsed, fresh=fresh, totals=trace, launches=launches)
    else:
        sample = extension_case_runner.measure(sim, case['nenv'], case['segments'])
        assert not sample['accounting']['host_copies']
        record = dict(wall_seconds=sample['wall_seconds'], execute_seconds=sample['execute_seconds'],
                      totals=sample['accounting']['totals'])
    _check_launches(case)
    state = {name: values[order] for name, values in _snapshot(sim).items()}
    actual = {name: state[name] for name in expected}
    checks = extension_case_runner.compare(actual, expected, rules, case['nenv'])
    _, joint = _target(case['data'], index, entry)
    peaks = defaultdict(float)
    active = joint['solved']
    for sweep in range(sequence.ROUNDS):
        _solve(peaks, joint['system'][:, sweep][active], joint['rhs'][:, sweep][active],
               actual[f'pr_delta_multiplier_{sweep}'][active], joint['delta_multiplier'][:, sweep][active], sweep + 1)
    record.update(frame=index, solve=dict(peaks), checks=checks)
    return state, record, (actual, expected, rules)


@pytest.fixture(scope='module', params=[1, 7, 129])
def batch(request, tmp_path_factory):
    case = _case(request.param, 0)
    live, allocations = extension_case_runner.warm_up(case)
    return {level: _fork(case, live, allocations, level, tmp_path_factory.mktemp('restart') / 'loaded.state')
            for level in ('3', '4')}


def _fork(case, live, allocations, level, path):
    count = case['nenv']
    live.reset()
    cold = _snapshot(live)
    live.write(**case['inputs'])
    direct, reverse = slice(None), slice(None, None, -1)
    saved, first, _ = _advance(live, case, 0, direct)
    for name in ('pr_multiplier', 'pr_distance_old_multiplier', 'pr_body_impulse', 'pr_angular_impulse'):
        assert np.all(np.any(saved[name] != 0, axis=-1)), name
    ids = 111 + 17 * np.arange(count)
    _, traffic = observed(live, lambda: save_state(live, path, env_ids=ids))
    assert traffic and all(event[0] == 'out' for event in traffic)
    original = path.read_bytes()
    resumed, frozen = restore_branches(live, path, env_ids=ids[reverse])
    check_branch_ownership(live, resumed)
    restore = _trace(resumed, 0)
    _equal_rows(_snapshot(resumed), reverse, saved, direct)
    continuous, restored, probes = [first], [], []
    for index in range(1, len(case['frames'])):
        target, sample, _ = _advance(live, case, index, direct)
        continuous.append(sample)
        result, sample, probe = _advance(resumed, case, index, reverse, fresh=index == 1)
        restored.append(sample)
        probes.append(probe)
        _equal_rows(result, direct, target, direct)
        _equal_rows(_snapshot(live), direct, target, direct)
        _equal_rows(_snapshot(frozen), reverse, saved, direct)
    assert path.read_bytes() == original
    record = dict(level=level, nenv=count, archive_bytes=len(original), warmup=allocations, restore=restore,
                  save_reads=len(traffic), save_bytes=sum(event[-1] for event in traffic),
                  continuous=continuous, restored=restored)
    return record, saved, cold, probes


@pytest.mark.parametrize('level', ['3', '4'])
def test_restart(batch, level, record_property):
    record, saved, _, probes = batch[level]
    reordered, replaced, reactivated = (probe[0] for probe in probes)
    for name in ('pr_claimed_slot', 'pr_distance_claimed_slot'):
        assert np.all(reordered[name][..., 0] == [1, 0])
        assert np.all(reactivated[name][::4, 1] == -1)
    np.testing.assert_array_equal(reordered['pr_previous_multiplier'], saved['pr_multiplier'][:, ::-1])
    assert np.all(replaced['pr_claimed_slot'][:, 1] == -1)
    assert not replaced['pr_previous_multiplier'][:, 1].any()
    assert np.all(replaced['pr_distance_claimed_slot'][:, 1] == 1)
    assert not reactivated['pr_distance_initial_multiplier'][::4, 1].any()
    record_property('restart', json.dumps(record, allow_nan=False))


@pytest.mark.parametrize('level', ['3', '4'])
def test_reject_faults(batch, level):
    record, saved, cold, probes = batch[level]
    actual, expected, rules = probes[0]
    for name, wrong in [('pr_previous_multiplier', saved['pr_multiplier']),
                        ('pr_distance_initial_multiplier', actual['pr_distance_initial_multiplier'][:, ::-1]),
                        ('pr_body_impulse', 2 * actual['pr_body_impulse']),
                        ('pr_angular_impulse', 2 * actual['pr_angular_impulse']),
                        ('pr_position', actual['pr_position'] + actual['pr_correction_0'][:, :1, 3:])]:
        with pytest.raises(ValueError, match=name):
            extension_case_runner.compare(actual | {name: wrong}, expected, rules, record['nenv'])
    with pytest.raises(AssertionError, match='qpos'):
        _equal_rows(saved | {'qpos': cold['qpos'], 'qvel': cold['qvel']}, slice(None), saved, slice(None))
