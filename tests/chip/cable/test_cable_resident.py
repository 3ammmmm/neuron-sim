"""Resident cable trajectories through the public Sim."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher, loader
from neuron_sim.cable.core import step_cable
from neuron_sim.sim import Sim
from neuron_sim.cable.core import cable_step_state as schema
from tests.support.cases import cable_compare_frames as cycle
from tests.cable.core import test_cable_step_entry as numpy_ref
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

SEGMENTS = ('cable_resident', 'cable_handoff', 'cable_step_entry')
PHASES = (*cycle.PHASES, 'cross', 'sparse')


def _commands(count, seed):
    target = None
    offset = np.random.default_rng(seed).integers(-8, 9, count).astype(np.float32) / 1024
    for index in range(len(cycle.PHASES)):
        frame = cycle.inputs(count, index, target)
        if frame.target is not None:
            target = frame.target
            frame.controls['external_force'][:, 0, 0, 0] += offset
        yield frame.target, frame.controls
    cross = {name: value.copy() for name, value in target.items()}
    cross['arc'][:] = target['arc'][..., :1] + np.array([0, .5, 2.75, 3.5, 4], np.float32)
    yield cross, dict(speed=-.25)
    sparse = {name: value.copy() for name, value in cross.items()}
    sparse['node_id'][::2, :, 2] = -1
    yield sparse, dict(speed=.25)


def _expected(target, controls, previous):
    if previous is not None:
        same = np.all((target['arc'] == previous['arc']) & (target['node_id'] == previous['node_id']), axis=-1)
        target = target | {'length': np.where(same[..., None], previous['length'], target['length'])}
    if np.any(target['node_id'] < 0):
        return numpy_ref.reference(target, controls, previous)
    return cycle.reference(target, controls, previous)


def _pack(expected):
    from neuron_sim.cable.core import cable_step_entry as entry
    packed = entry.bind(numpy_ref.MODEL, expected, cycle.MATERIALS, numpy_ref.DT)
    diagnostics = np.zeros_like(packed.initial)
    for start, name in enumerate(('predicted_position', 'node_force', 'reaction')):
        diagnostics[..., 3 * start:3 * start + 3] = expected[name]
    for column, name in enumerate(('length', 'actual_length', 'tension', 'actual_change', 'work', 'no_response'), 9):
        diagnostics[..., :-1, column] = expected[name]
    masks = packed.masks.copy()
    masks[..., 1] = 0
    return dict(restored=packed.initial, diagnostics=diagnostics, old_ids=packed.new_ids, masks=masks)


def _case(count, seed):
    from neuron_sim.cable.core import cable_resident as resident
    from neuron_sim.cable.core import cable_step_entry as entry
    OUTPUTS = (*resident.BINDING.writes, 'time', 'qpos', 'qvel')
    model = loader.put_model(loader.compile_source(cycle.XML))
    commands = list(_commands(count, seed))
    target, controls = commands[0]
    stream = resident.Frames(model, target, cycle.MATERIALS, **controls)
    frames = [{}]
    resolved = [(target, controls)]
    for grid, updates in commands[1:]:
        frames.append(stream.prepare(grid, **updates))
        target = target if grid is None else grid
        controls = controls | updates
        resolved.append((target, controls))

    def reference(state):
        index = int(state['time'][0] / numpy_ref.DT)
        equal(state['time'], index * numpy_ref.DT)
        for name, value in (stream.seed | frames[index]).items():
            if not index or name not in resident.BINDING.writes:
                equal(state[name], value, err_msg=name)
        previous = None
        if index:
            prior = resolved[index - 1][0]
            previous = entry.unpack(model, prior, SimpleNamespace(**state))
            equal(state['old_ids'], (stream.seed | frames[index - 1])['new_ids'])
        expected = _pack(_expected(*resolved[index], previous))
        expected.update(time=state['time'] + numpy_ref.DT, qpos=state['qpos'] + numpy_ref.DT * state['qvel'],
                        qvel=state['qvel'])
        rules = {name: dict(kind='float' if name in ('restored', 'diagnostics') else 'exact') for name in expected}
        return expected, rules

    inputs = dict(qpos=np.zeros((count, 1), np.float32), qvel=np.full((count, 1), .5, np.float32))
    return dict(name=f'cycle_{count}', capability='cable', source=cycle.XML, nenv=count, inputs=inputs,
                segments=SEGMENTS, models={}, extensions=(step_cable.extension(model, device='trn'),),
                initial=stream.seed, frames=frames, outputs=OUTPUTS, reference=reference)


def cases(capability, seed):
    if capability != 'cable':
        raise ValueError('expected cable')
    yield _case(7, seed)


def _traffic(sim):
    report = sim.accounting()
    return dict(copies=report['host_copies'], **{key: report['totals'][key] for key in ('bytes_in', 'bytes_out')})


def _delta(sim, before):
    return {name: value - before[name] for name, value in _traffic(sim).items()}


def public_run(count, seed=0):
    from neuron_sim.cable.core import cable_resident as resident
    OUTPUTS = (*resident.BINDING.writes, 'time', 'qpos', 'qvel')
    case = _case(count, seed)
    sim = Sim(cycle.XML, count, 'trn')
    commands = list(_commands(count, seed))
    target, controls = commands[0]
    before = _traffic(sim)
    cable = step_cable.enable(sim, target, cycle.MATERIALS, **controls)
    enable = _delta(sim, before)
    sim.write(**case['inputs'])
    fields = (*case['initial'], 'time', 'qpos', 'qvel')
    initial = sim.read(*fields)
    sim.step(2)
    before = _traffic(sim)
    sim.reset()
    sim.write(**case['inputs'])
    reset = _delta(sim, before)
    records = []
    previous = initial
    independent = None
    committed = None
    for index, (grid, updates) in enumerate(commands):
        before = _traffic(sim)
        if index:
            cable.prepare(grid, **updates)
        prepare = _delta(sim, before)
        before = _traffic(sim)
        state = sim.read(*fields)
        snapshot = _delta(sim, before)
        for name, value in (previous | case['frames'][index]).items():
            assert state[name].tobytes() == value.tobytes(), (index, name)
        reference, rules = case['reference'](state)
        sample = gate.measure(sim, count, SEGMENTS)
        before = _traffic(sim)
        actual = cable.read()
        read = _delta(sim, before)
        before = _traffic(sim)
        output = sim.read(*OUTPUTS)
        audit = _delta(sim, before)
        sample.update(phase=PHASES[index],
                      public_transfers=dict(prepare=prepare, entry=snapshot, read=read, audit=audit),
                      entry_sha256={name: gate.digest(value) for name, value in state.items()},
                      checks=gate.compare(output, reference, rules, count))
        if not index:
            sample['public_transfers'].update(enable=enable, reset=reset)
        target = target if grid is None else grid
        controls = controls | updates
        expected = _expected(target, controls, committed)
        committed = actual
        independent = _expected(target, controls, independent)
        sample['independent_max_ratio'] = max(
            float(np.max(abs(actual[name] - value.astype(float)) / (gate.EPS * (1 + abs(value.astype(float))))))
            for name, value in independent.items() if value.dtype == np.float32)
        records.append((sample, actual, expected))
        previous = state | output
    return records


def attach_public_runs(report):
    """Add separate enable/prepare/read measurements without changing the samples."""
    record = report['project_specific']['cycle_7']
    for level in report['levels']:
        records = public_run(record['nenv'], report['seed'])
        samples = record['levels'][level]['frames']
        for sample, (public, actual, expected) in zip(samples, records, strict=True):
            numpy_ref.check(actual, expected, schema.AXES)
            assert public['entry_sha256'] == sample['entry_sha256']
            assert public['checks'] == sample['checks']
            names = ('arc', 'node_id', 'mass', 'length', 'internal_extension', 'tension', 'reaction', 'velocity')
            sample['public_api'] = dict(phase=public['phase'], transfers=public['public_transfers'],
                                        independent_max_ratio=public['independent_max_ratio'],
                                        wall_seconds=public['wall_seconds'], execute_seconds=public['execute_seconds'],
                                        state={name: actual[name].tolist() for name in names})
    return report


@pytest.fixture(scope='module', params=[1, 7, 256])
def trajectory(request):
    try:
        return public_run(request.param)
    finally:
        launcher.set_recorder(None)


@pytest.mark.parametrize('index', range(len(PHASES)), ids=PHASES)
def test_replay(trajectory, index):
    sample, actual, expected = trajectory[index]
    numpy_ref.check(actual, expected, schema.AXES)
    equal(actual['arc'].view(np.uint32), expected['arc'].view(np.uint32))
    count = len(actual['arc'])
    gate.check_step(sample, count, SEGMENTS)
    assert sample['accounting']['host_copies'] == 0
    steps = sample['plan']['steps']
    assert [step['segment'] for step in steps[-2:]] == ['integrate_euler', 'cable_resident']
    batches = (count + 127) // 128
    kernels = [call['kernel'] for call in steps[-1]['launches'] if call['kernel'] in SEGMENTS]
    assert kernels == [name for name in SEGMENTS[1:] for _ in range(batches)]
    transfers = sample['public_transfers']
    assert transfers['prepare']['bytes_out'] == transfers['read']['bytes_in'] == 0
    assert (transfers['prepare']['bytes_in'] > 0) == bool(index)
    assert all(transfers[name]['bytes_out'] > 0 for name in ('entry', 'read', 'audit'))


def test_slack_tight_supports(trajectory):
    start, tight, release, again, reset, hold, cross, sparse = [record[1] for record in trajectory]
    for frame in (start, release):
        equal(frame['tension'][0], 0)
        equal(frame['work'][0], 0)
        equal(frame['reaction'][0, 0, [0, -1]], -frame['node_force'][0, 0, [0, -1]])
    for frame, moving in ((tight, -1), (again, 0)):
        assert np.all(frame['tension'][0] > 0) and np.all(frame['work'][0] > 0)
        equal(frame['velocity'][0, 0, moving, 2], .125 if moving == -1 else -.125)
        equal(frame['velocity'][0, 0, -1 - moving], 0)
        load = frame['reaction'] + frame['node_force']
        assert load[0, 0, 0, 0] < 0 < load[0, 0, -1, 0]
    equal(reset['length'], hold['length'])
    assert np.any(reset['internal_extension'] != hold['internal_extension'])
    assert cross['arc'][0, 0, 1] < hold['arc'][0, 0, 1] < hold['arc'][0, 0, 2] < cross['arc'][0, 0, 2]
    equal(cross['mass'][0, 0, 1], .5 * hold['mass'][0, 0, 0] + hold['mass'][0, 0, 1] + .75 * hold['mass'][0, 0, 2])
    equal(sparse['node_id'][::2, 0, 2], -1)
    equal(sparse['tension'][::2, 0, 2], 0)
    equal(sparse['actual_length'][::2, 0, 2], 0)
    assert np.all(sparse['actual_length'][::2, 0, 1] > 0)
    if len(start['arc']) > 1:
        equal(tight['tension'][1], 0)
        assert np.all(tight['actual_change'][0] < 0) and np.all(tight['actual_change'][1] > 0)
        assert reset['arc'][1, 0, 0] > again['arc'][1, 0, -1]


def test_reject_stale_and_misrouted(trajectory):
    _, tight, _ = trajectory[1]
    _, released, expected = trajectory[2]
    faults = dict(tension=tight['tension'], actual_change=tight['actual_change'], reaction=tight['reaction'])
    if len(released['arc']) > 1:
        position = released['position'].copy()
        position[-1] = position[0]
        faults['position'] = position
    for name, wrong in faults.items():
        with pytest.raises(AssertionError):
            numpy_ref.check(released | {name: wrong}, expected, [name])
