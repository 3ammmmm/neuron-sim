"""Trainium fixed-pair connectivity, indexed reset and sleep history.

Continuous public Trainium steps for a supported mixed joint chain.

Initial loads and partial physical batches on Trainium.

Public Trainium steps for a supported mixed maximal-coordinate chain.
"""

import fcntl

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.constraint.maximal import step_maximal_joint
from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.sim import Sim
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING, Joint
from neuron_sim.constraint.maximal.maximal_joint_step import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from tests.support.cases import joint_sleep_reset as scenario
from tests.solver.sleep.test_step_sleep_behaviour import XML
from tests.solver.sleep.test_sleep_topology_reset_reference import topology_reset_inputs
from tests.support.cases import maximal_joint_compare_frames
from tests.constraint.maximal.test_maximal_joint_compare_frames import _check as _check_maximal_joint_compare_frames
from tests.support.cases.maximal_joint_step_reference import DT, State
from tests.support.cases import maximal_joint_step_reference as reference
from tests.constraint.maximal.test_maximal_joint_step_reference import _check as _check_maximal_joint_step_reference
from tests.constraint.maximal.test_step_maximal_joint_behaviour import XML as XML_step_maximal_joint
from tests.constraint.maximal.test_step_maximal_joint_behaviour import _inputs, _replay, _result
from tests.constraint.maximal.test_maximal_joint_step import BOUND, _compare, _residuals
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

SEGMENTS = ('step_maximal_joint_resident', 'step_sleep')
JOINTS = tuple(Joint('fixed', ends, ((0., 0., 0.),) * 2) for ends in ((0, 1), (2, 3)))
OUTPUTS = step_maximal_joint.BINDING.writes + step_sleep.BINDING.writes + (
    'maximal_active', 'sleep_edges', 'sleep_valid')


def _setup(model, data):
    nenv = data.nenv
    joint = Sim(XML, nenv, 'trn')
    step_maximal_joint.enable(joint, xpos=data.xpos, xquat=data.xquat, velocity=data.qvel[..., :3],
                              omega=data.qvel[..., 3:], mass=2., inertia=np.eye(3) / 2, joints=JOINTS,
                              active=False, beta=0.)
    sleep = Sim(XML, nenv, 'trn')
    step_sleep.enable(sleep, nbody=model.nbody, nedge=model.nedge, linear_threshold=model.linear_threshold,
                      angular_threshold=model.angular_threshold, sleep_duration=model.sleep_duration,
                      xpos=data.xpos, xquat=data.xquat, edges=data.edges, inv_mass=data.inv_mass,
                      inv_inertia=data.inv_inertia, qvel=data.qvel)
    extensions = step_extension.declarations(joint._model) + step_extension.declarations(sleep._model)
    initial = step_extension.read_state(joint) | step_extension.read_state(sleep)
    return dict(source=XML, nenv=nenv, inputs={}, extensions=extensions, initial=initial, segments=SEGMENTS)


def _joint(state, drive, dt):
    speed = state['maximal_velocity'] + drive['maximal_force'] * (dt / 2)
    position = state['maximal_xpos']
    active = drive['maximal_active']
    impulse = np.zeros((*active.shape, 6), np.float32)
    anchors = position.reshape(-1, 2, 2, 3)
    pairs = speed.reshape(anchors.shape)
    impulse[..., :3] = np.where(active[..., None], pairs[:, :, 0] - pairs[:, :, 1], 0)
    projected = np.where(active[..., None, None], pairs.mean(axis=2, keepdims=True), pairs).reshape(speed.shape)
    return dict(maximal_velocity=projected, maximal_xpos=position + projected * dt,
                maximal_xquat=state['maximal_xquat'], maximal_omega=state['maximal_omega'],
                maximal_impulse=impulse, maximal_no_response=~active, maximal_active=active,
                maximal_anchors=anchors, maximal_anchor_velocity=pairs)


def _expected(joint, data):
    return joint | {'sleep_' + name: getattr(data, name) for name in (*sleep_step.BINDING.writes, 'edges', 'valid')}


def _rules(expected):
    return {name: dict(kind='float' if value.dtype.kind == 'f' and name != 'sleep_quiet_time' else 'exact')
            for name, value in expected.items()}


def _check(actual, expected):
    checks = gate.compare(actual, expected, _rules(expected), len(actual['sleep_reset']))
    np.testing.assert_array_equal(actual['sleep_valid'], ~actual['maximal_no_response'])
    labels = actual['sleep_body_island']
    np.testing.assert_array_equal(labels[:, 0::2] == labels[:, 1::2], actual['sleep_valid'])
    assert (labels[:, 1] != labels[:, 2]).all()
    return max(item.get('max_ratio', 0.) for item in checks.values())


def _solve(actual, expected):
    pairs = expected['maximal_anchor_velocity']
    relative = np.zeros_like(expected['maximal_impulse'])
    relative[..., :3] = pairs[:, :, 1] - pairs[:, :, 0]
    system = dict(no_response=expected['maximal_no_response'], relative_velocity=relative,
                  response=np.broadcast_to(np.diag([1., 1., 1., 4., 4., 4.]), (*relative.shape, 6)),
                  impulse=expected['maximal_impulse'])
    condition, residual, forward = scenario.solve_metrics(system, actual['maximal_impulse'])
    assert residual <= 1 and forward <= 1
    return dict(condition=condition, residual_ratio=residual, forward_ratio=forward)


def _transaction(before, after, initial, ids):
    keep = np.ones(len(before['time']), bool)
    keep[ids] = False
    for name, value in after.items():
        assert value[keep].tobytes() == before[name][keep].tobytes(), name
        assert value[ids].tobytes() == initial[name][ids].tobytes(), name


def _transfers(sim):
    report = sim.accounting()
    return report['copies'] | {key: report['totals'][key] for key in ('bytes_in', 'bytes_out')}


def _trajectory(nenv, seed, *, replay):
    model, start = scenario.initialize(nenv, seed)
    schedule = list(scenario.operations(nenv, seed))
    request = schedule[3]
    ids = request.env_ids
    selected = np.zeros(nenv, bool)
    selected[ids] = True
    _, restored = scenario.initialize(nenv, seed)
    pose = request.qpos.reshape(-1, 4, 7)
    restored.xpos[ids], restored.xquat[ids] = pose[..., :3], pose[..., 3:]
    restored.qvel[ids] = request.qvel.reshape(-1, 4, 6)
    restored.quiet_time.fill(0)
    restored.qacc_warmstart.fill(0)
    case = _setup(model, restored)
    sim, allocation = gate.warm_up(case)
    sim.reset()
    initial = case['initial'] | sim.read('time', 'qpos')
    step_sleep.write(sim, **{key: getattr(start, key) for key in (
        'xpos', 'xquat', 'qvel', 'quiet_time', 'qacc_warmstart')})
    reference = scenario.frames(nenv, seed)
    joint = dict(maximal_xpos=restored.xpos, maximal_velocity=restored.qvel[..., :3],
                 maximal_xquat=restored.xquat, maximal_omega=restored.qvel[..., 3:])
    for name, value in joint.items():
        np.testing.assert_array_equal(initial[name], value, strict=True)
    data = start
    history, samples, drives, targets = [], [], [], []
    pending = np.zeros_like(data.sleeping)
    pending[np.arange(nenv), 2 * (1 - np.arange(nenv) % 2)] = True
    pending[~selected & (np.arange(nenv) % 3 != 1)] = False
    load = -list(topology_reset_inputs(nenv, np.float32))[12].force
    for index, op in enumerate(schedule):
        if index == 3:
            step_sleep.write(sim, wake_request=pending)
            before = sim.read(*initial)
            overrides = request.qpos[:, 1:2].copy()
            sim.reset(env_ids=ids, qpos=overrides)
            after = sim.read(*initial)
            initial['qpos'][ids] = overrides
            _transaction(before, after, initial, ids)
            transaction = next(reference).transaction
            np.testing.assert_array_equal(transaction['selected'], selected)
            np.testing.assert_array_equal(after['sleep_qvel'][ids].reshape(len(ids), -1), transaction['qvel'][ids])
            for name in ('quiet_time', 'sleeping'):
                np.testing.assert_array_equal(after['sleep_' + name], transaction[name])
            for name in ('maximal_xpos', 'maximal_velocity', 'maximal_xquat', 'maximal_omega'):
                joint[name] = joint[name].copy()
                joint[name][ids] = initial[name][ids]
            data = data.replace(**{name: getattr(data, name).copy() for name in sleep_step.BINDING.reads})
            data.wake_request[:] = pending
            for name in sleep_step.BINDING.reads:
                getattr(data, name)[ids] = getattr(restored, name)[ids]
            data = data.replace(reset=selected)
            step_sleep.write(sim, reset=selected)
        force = load if index == 4 else op.force if index < 4 else np.zeros_like(load)
        drive = dict(maximal_active=op.lock, maximal_force=force[..., :3].copy(), sleep_valid=op.lock.copy())
        if index <= 4:
            step_sleep.write(sim, xfrc_applied=force)
            data = data.replace(xfrc_applied=force)
        if index == 4:
            case['initial'] = step_extension.read_state(sim)
        joint = _joint(joint, drive, model.dt)
        data = sleep_step.run(model, data.replace(valid=~joint['maximal_no_response']))
        expected = _expected(joint, data)
        if index < 3:
            baseline = next(reference).expected
            for name in sleep_step.BINDING.writes:
                np.testing.assert_array_equal(expected['sleep_' + name], baseline[name], err_msg=name)
        if index >= 4:
            drives.append(drive)
            targets.append(expected)
            if not replay:
                continue
        sim.write(maximal_active=op.lock, maximal_force=drive['maximal_force'])
        sim.write(sleep_valid=sim.read('maximal_active')['maximal_active'])
        transfers = _transfers(sim)
        sample = gate.measure(sim, nenv, SEGMENTS)
        actual = sim.read(*OUTPUTS)
        peak = _check(actual, expected)
        samples.append(dict(step=index, before_measure=transfers, readback=_transfers(sim),
                            launches=sample['accounting']['launches'], totals=sample['accounting']['totals'],
                            wall_seconds=sample['wall_seconds'], max_ratio=peak, solve=_solve(actual, expected)))
        history.append((actual, expected))

    def reference_step(entry):
        index = int(entry['time'][0] / model.dt)
        target = targets[index]
        return target, _rules(target)

    case.update(capability='joint_sleep_reset', name=f'fixed_pairs_{nenv}', frames=drives,
                outputs=OUTPUTS, reference=reference_step, models={})
    if replay and not selected.all():
        neighbor = np.flatnonzero(~selected)[0]
        prior = sim.read(*initial)
        sim.reset(env_ids=np.append(ids, neighbor), qpos=np.vstack((overrides, overrides[:1])))
        with pytest.raises(AssertionError, match='maximal_'):
            _transaction(prior, sim.read(*initial), initial, ids)
    return case, history, (before, after, initial, ids), dict(warmup=allocation, env_ids=ids.tolist(), frames=samples)


def cases(capability, seed):
    if capability != 'joint_sleep_reset':
        raise ValueError(capability)
    yield _trajectory(129, seed, replay=False)[0]


def _collect():
    try:
        _, history, transaction, record = _trajectory(129, 0, replay=True)
        return history, transaction
    finally:
        launcher.set_recorder(None)


@pytest.fixture(scope='module')
def run(request, tmp_path_factory):
    if not hasattr(request.config, 'workerinput'):
        return _collect()
    folder = tmp_path_factory.getbasetemp().parent
    path = folder / 'joint_sleep_reset.npz'
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            history, transaction = _collect()
            frames = [state for pair in history for state in pair] + list(transaction[:3])
            np.savez(path, ids=transaction[-1], **{f'{index}.{name}': value for index, state in enumerate(frames)
                                                  for name, value in state.items()})
            return history, transaction
        states = {}
        with np.load(path, allow_pickle=False) as arrays:
            for label in arrays.files:
                if label != 'ids':
                    index, name = label.split('.')
                    states.setdefault(int(index), {})[name] = arrays[label]
            end = len(states) - 3
            return [(states[index], states[index + 1]) for index in range(0, end, 2)], (
                states[end], states[end + 1], states[end + 2], arrays['ids'])


@pytest.mark.parametrize('index', range(11))
def test_continuous(run, index):
    actual, expected = run[0][index]
    _check(actual, expected)
    _solve(actual, expected)


def test_selection(run):
    before, after, initial, ids = run[1]
    np.testing.assert_array_equal(ids, [128, 0, 127])
    _transaction(before, after, initial, ids)
    assert before['sleep_active'][ids].any() and before['sleep_sleeping'][ids].any()
    assert before['sleep_wake_request'][ids].any(axis=1).all()
    assert not after['sleep_wake_request'][ids].any()
    assert after['sleep_wake_request'][1].any()
    assert run[0][3][0]['sleep_first_awake'][1, :2].all()


def test_first_load(run):
    ids = run[1][-1]
    prior, loaded, following = (run[0][index][0] for index in (3, 4, 5))
    assert not prior['sleep_wake'][ids].any()
    assert loaded['sleep_wake'][ids, 2:].all()
    assert not following['sleep_wake'].any()
    speed = prior['sleep_qvel'][ids, 3, 0] - 1 / 8
    np.testing.assert_array_equal(loaded['sleep_qvel'][ids, 3, 0], speed)
    np.testing.assert_array_equal(loaded['sleep_xpos'][ids, 3, 0], prior['sleep_xpos'][ids, 3, 0] + speed / 8)


@pytest.mark.parametrize('name', ['sleep_quiet_time', 'maximal_velocity', 'maximal_active'])
def test_reject_neighbor_clear(run, name):
    before, after, initial, ids = run[1]
    damaged = after | {name: after[name].copy()}
    damaged[name][1] = 0
    with pytest.raises(AssertionError, match=name):
        _transaction(before, damaged, initial, ids)


@pytest.mark.parametrize(('index', 'name'), [(3, 'sleep_wake'), (4, 'sleep_qvel'), (7, 'sleep_body_island')])
def test_reject_bad_step(run, index, name):
    actual, expected = run[0][index]
    damaged = actual | {name: actual[name].copy()}
    if index == 3:
        damaged[name][128] = run[1][0]['sleep_wake_request'][128]
    elif index == 4:
        damaged[name][127, 3] = run[0][3][0][name][127, 3]
    else:
        damaged[name][128, 2:] = damaged[name][128, 0]
    with pytest.raises(ValueError, match=name):
        _check(damaged, expected)


NENV = 129
DRIVES = ('force', 'torque', 'gravity', 'beta')
TARGETS = [0, 1, 2, 3, 4, 5, NENV - 1]


def _ports(values):
    return {'maximal_' + name: value for name, value in values.items()}


def _state(values):
    return {name.removeprefix('maximal_'): value for name, value in values.items() if name.startswith('maximal_')}


def _batch(frame, lanes):
    batch = {name: value[lanes] for name, value in frame.inputs.items() if name != 'joints'}
    for name in ('force', 'torque'):
        batch[name][6:-1] = 0
    return batch


def cases_maximal_joint_capability(capability, seed):
    if capability != 'maximal_joint':
        raise ValueError('expected maximal_joint')
    sequence = list(maximal_joint_compare_frames.frames())
    first = sequence[0]
    joints = first.inputs['joints']
    model = loader.put_model(loader.compile_source(maximal_joint_compare_frames.XML))
    item = adapter.extension(first.inputs['xpos'].shape[1], joints)
    resident, constants = adapter.resident_extension(model, item, NENV)
    lanes = np.random.default_rng(seed).integers(7, size=NENV)
    lanes[TARGETS] = np.arange(7)
    lanes[-2] = 6
    initial = _ports(_batch(first, lanes)) | constants
    frames = []
    previous = initial
    for frame in sequence:
        if frame.reset:
            break
        batch = _ports(_batch(frame, lanes))
        frames.append({name: value for name, value in batch.items() if name.removeprefix('maximal_') in DRIVES
                       and not np.array_equal(value, previous[name])})
        previous = batch

    def reference(entry):
        index = int(entry['time'][0] / DT)
        frame = sequence[index]
        state = _state(entry)
        expected = _batch(frame, lanes)
        for name in expected.keys() - set(State._fields):
            np.testing.assert_array_equal(state[name], expected[name], strict=True)
        for name, value in constants.items():
            np.testing.assert_array_equal(entry[name], value, strict=True)
        result = frame.replay(state)
        output = _ports({name: value.astype(entry['maximal_' + name].dtype) for name, value in result.items()})
        rules = {name: dict(kind='float' if value.dtype == np.float32 else 'exact')
                 for name, value in output.items()}
        exact = {name: entry[name] for name in resident.binding.reads if name not in output}
        exact.update(time=entry['time'] + DT, qpos=entry['qpos'] + DT * entry['qvel'], qvel=entry['qvel'])
        output.update(exact)
        rules.update({name: dict(kind='exact') for name in exact})
        return output, rules

    inputs = dict(qvel=np.full((NENV, 1), 2, np.float32), qpos=np.zeros((NENV, 1), np.float32),
                  time=np.zeros(NENV, np.float32))
    yield dict(name='supported_chain', capability=capability, source=maximal_joint_compare_frames.XML, nenv=NENV,
               extensions=(resident,), initial=initial, inputs=inputs, frames=frames, models={},
               segments=[resident.binding.segment], outputs=[*inputs, *(spec.name for spec in resident.state)],
               reference=reference)


def _launches(sample, segment):
    gate.check_step(sample, NENV, [segment])
    steps = sample['plan']['steps']
    assert [step['segment'] for step in steps[-2:]] == ['integrate_euler', segment]
    assert [event['nenv'] for event in steps[-1]['launches'] if event['kernel'] == segment] == [128, 1]
    assert sample['accounting']['host_copies'] == 0
    assert sample['accounting']['totals']['bytes_out'] == 0


def trajectory_record(report):
    """Archive one measured trajectory, not an official capability grade."""
    assert report['capability'] == 'maximal_joint' and report['levels'] == ['3', '4']
    assert not report['segment_records']
    (name, trajectory), = report['project_specific'].items()
    return dict(capability=report['capability'], case_module=report['case_module'], seed=report['seed'],
                name=name, **trajectory)


def _collect_maximal_joint_capability():
    sequence = list(maximal_joint_compare_frames.frames())
    joints = sequence[0].inputs['joints']
    assert [(joint.kind, joint.body_id) for joint in joints] == [
        ('hinge', (0, 1)), ('ball', (1, 2)), ('slider', (2, 3)), ('fixed', (3, 4))]
    lanes = np.arange(NENV) % 7
    lanes[-2:] = 6
    sim = Sim(maximal_joint_compare_frames.XML, NENV, 'trn')
    adapter.enable(sim, joints=joints, **_batch(sequence[0], lanes))
    initial = adapter.read_state(sim)
    for name, value in _batch(sequence[0], lanes).items():
        _same(initial[name], value)
    sim.step(1)
    segment = 'step_maximal_joint_resident'
    sim.reset()
    snapshots = {'initial': initial}
    for frame in sequence:
        batch = _batch(frame, lanes)
        ids = list(frame.reset)
        if ids:
            sim.reset(ids)
        adapter.set_inputs(sim, **{name: batch[name] for name in DRIVES})
        snapshots[f'in{frame.index}'] = adapter.read_state(sim)
        sample = gate.measure(sim, NENV, [segment])
        _launches(sample, segment)
        snapshots[f'out{frame.index}'] = adapter.read_state(sim)
    sim.reset()
    sim.step(1)
    loads = _batch(sequence[1], lanes)
    loads['force'][-1] = 0
    adapter.set_inputs(sim, **{name: loads[name] for name in DRIVES})
    gate.measure(sim, NENV, [segment])
    snapshots['missing_force'] = adapter.read_state(sim)
    launcher.set_recorder(None)
    return snapshots


@pytest.fixture(scope='module')
def history(request, tmp_path_factory):
    """Use one chip owner per pytest invocation, including under xdist."""
    if not hasattr(request.config, 'workerinput'):
        return _collect_maximal_joint_capability()
    directory = tmp_path_factory.getbasetemp().parent
    path = directory / 'maximal_joint_capability.npz'
    with (directory / 'maximal_joint_capability.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            records = _collect_maximal_joint_capability()
            np.savez(path, **{f'{key}.{name}': value for key, state in records.items()
                             for name, value in state.items()})
            return records
        records = {}
        with np.load(path, allow_pickle=False) as data:
            for label, value in data.items():
                key, name = label.split('.')
                records.setdefault(key, {})[name] = value
        return records


@pytest.fixture(scope='module')
def sequence():
    return list(maximal_joint_compare_frames.frames())


@pytest.mark.parametrize('index', range(9))
def test_public_trajectory_and_partial_reset(history, sequence, index):
    frame = sequence[index]
    initial = history['initial']
    previous = history[f'out{index - 1}'] if index else initial
    entry, actual = history[f'in{index}'], history[f'out{index}']
    ids = list(frame.reset)
    for name in BINDING.writes:
        expected = previous[name].copy()
        expected[ids] = initial[name][ids]
        _same(entry[name], expected)
    for name in DRIVES:
        _same(entry[name][TARGETS], frame.inputs[name])
    for name in ('force', 'torque'):
        assert not entry[name][6:-1].any()
    for name in State._fields:
        _same(initial[name][TARGETS], sequence[0].inputs[name])
        _same(actual[name][:, 0], initial[name][:, 0])
    for name in actual.keys() - set(BINDING.writes):
        _same(actual[name], entry[name])
    replay = frame.replay(entry)
    _check_maximal_joint_compare_frames(actual, replay)
    _validate(_replay(entry, frame.inputs['joints']), actual)


def test_missing_tail_load_is_detected(history, sequence):
    entry, actual = history['in1'], history['out1']
    assert not np.array_equal(actual['velocity'][-1], actual['velocity'][-2])
    wrong = history['missing_force']
    for name in BINDING.writes:
        _same(actual[name][:-1], wrong[name][:-1])
    assert not np.array_equal(actual['velocity'][-1], wrong['velocity'][-1])
    with pytest.raises(AssertionError):
        _check_maximal_joint_compare_frames(wrong, sequence[1].replay(entry))


@pytest.mark.parametrize('nenv', [1, 129])
def test_initial_load_and_tail_batch(nenv):
    _, initial, inputs = _inputs(nenv)
    force = np.zeros_like(inputs['xpos'])
    force[-1, -1] = [1, -2, 3]
    sim = Sim(XML_step_maximal_joint, nenv, 'trn')
    adapter.enable(sim, **inputs, force=force)
    _same(adapter.read_state(sim)['force'], force)
    sim.step(1)
    sim.reset()
    entry = adapter.read_state(sim)
    _same(entry['force'], force)
    for name, value in initial._asdict().items():
        _same(entry[name], value)
    _validate(_replay(entry, inputs['joints']), _measure(sim, nenv))


SEGMENT = 'step_maximal_joint_resident'
NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION = 7


def _same(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _measure(sim, nenv=NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION):
    sample = gate.measure(sim, nenv, ['integrate_euler', SEGMENT])
    steps = sample['plan']['steps']
    assert [step['segment'] for step in steps[-2:]] == ['integrate_euler', SEGMENT]
    launches = [event for step in steps for event in step['launches']]
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    assert [event['nenv'] for event in launches if event['kernel'] == SEGMENT] == batches
    assert all(event['kernel'] == SEGMENT for event in steps[-1]['launches'])
    assert sample['accounting']['host_copies'] == 0
    return adapter.read_state(sim)


def _loads():
    force, torque = np.random.default_rng(920).normal(0, .25, (2, NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, 5, 5, 3)).astype(np.float32)
    force[:, 1] = force[:, 0]
    torque[:, 2] = torque[:, 1]
    force[:, 3], torque[:, 3] = force[:, 2], torque[:, 2]
    force[:, 4], torque[:, 4] = 0, 0
    return force, torque


def _collect_maximal_joint_resident_integration():
    _, initial, inputs = _inputs(NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION)
    device = Sim(XML_step_maximal_joint, NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, 'trn')
    adapter.enable(device, **inputs)
    uploaded = adapter.read_state(device)
    for name, value in initial._asdict().items():
        _same(uploaded[name], value)
    _same(uploaded['fixed'], np.broadcast_to(inputs['fixed'], (NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, 5)))
    device.step(1)
    _check_permissions(device)
    device.reset(qvel=np.full((NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, 1), 2, np.float32))
    force, torque = _loads()
    updates = [dict(force=force[:, 0], torque=torque[:, 0]), dict(torque=torque[:, 1]),
               dict(force=force[:, 2]), {}, dict(force=force[:, 4], torque=torque[:, 4])]
    previous = initial._asdict()
    history = {}
    for index, changed in enumerate(updates):
        loads = dict(force=force[:, index], torque=torque[:, index])
        if changed:
            adapter.set_inputs(device, **changed)
        entry = adapter.read_state(device)
        for name in reference.State._fields:
            _same(entry[name], previous[name])
        for name, value in loads.items():
            _same(entry[name], value)
        actual = _measure(device)
        for name in entry.keys() - set(numpy_ref.BINDING.writes):
            _same(actual[name], entry[name])
        base = device.read('time', 'qpos')
        np.testing.assert_array_equal(base['time'], (index + 1) * reference.DT)
        np.testing.assert_array_equal(base['qpos'], 2 * (index + 1) * reference.DT)
        history[f'in{index}'] = entry
        history[f'out{index}'] = actual
        previous = actual
    device.reset(qvel=np.full((NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, 1), 2, np.float32))
    for changed in updates:
        if changed:
            adapter.set_inputs(device, **changed)
        gate.measure(device, NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, ['integrate_euler', SEGMENT])
    history['unobserved'] = adapter.read_state(device)
    device.reset()
    history['baseline'] = _measure(device)
    device.reset()
    device.write(env_ids=[5], maximal_force=np.ones((1, 5, 3), np.float32))
    history['loaded'] = _measure(device)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(launcher, '_run_extension', lambda *args: None)
        with pytest.raises(ValueError, match='missing chip launches'):
            gate.measure(device, NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION, [SEGMENT])
    return history


@pytest.fixture(scope='module')
def history_maximal_joint_resident_integration(request, tmp_path_factory):
    """Share only this pytest run's public snapshots across workers on one core."""
    if not hasattr(request.config, 'workerinput'):
        return _collect_maximal_joint_resident_integration()
    folder = tmp_path_factory.getbasetemp().parent
    path = folder / 'maximal_joint_resident_integration.npz'
    with (folder / 'maximal_joint_resident_integration.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            snapshots = _collect_maximal_joint_resident_integration()
            np.savez(path, **{f'{key}.{name}': value for key, state in snapshots.items()
                             for name, value in state.items()})
        result = {}
        with np.load(path, allow_pickle=False) as data:
            for label, value in data.items():
                key, name = label.split('.')
                result.setdefault(key, {})[name] = value
        return result


@pytest.fixture(scope='module')
def frames(history_maximal_joint_resident_integration):
    chain, initial, inputs = _inputs(NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION)
    return [(_replay(history_maximal_joint_resident_integration[f'in{index}'], inputs['joints']),
             history_maximal_joint_resident_integration[f'out{index}'], independent)
            for index, independent in enumerate(reference.trajectory(chain, initial, *_loads()))]


def _validate(replay, snapshot):
    result = _result(snapshot)
    expected = numpy_ref.run(**replay)
    _compare(result, expected, replay)
    _residuals(replay, result, expected)
    return result


@pytest.mark.parametrize('index', range(5))
def test_continuous_step(frames, index):
    replay, snapshot, independent = frames[index]
    result = _validate(replay, snapshot)
    chain, _, _ = _inputs(NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION)
    state = reference.State(*(replay[name] for name in reference.State._fields))
    target = reference.advance(chain, state, replay['force'], replay['torque'])
    assert not result.no_response.any()
    ratios = []
    for name in reference.State._fields:
        value = snapshot[name]
        _check_maximal_joint_step_reference(value, getattr(target.state, name), name)
        baseline = getattr(independent.state, name)
        ratios.append(np.max(abs(value.astype(float) - baseline) / (BOUND * (1 + abs(baseline)))))
    for slot, joint in enumerate(target.joints):
        value = result.impulse[:, slot, :joint.impulse.shape[1]]
        _check_maximal_joint_step_reference(value, joint.impulse, 'impulse')
        baseline = independent.joints[slot].impulse
        ratios.append(np.max(abs(value.astype(float) - baseline) / (BOUND * (1 + abs(baseline)))))


@pytest.mark.parametrize('fault', ['stale', 'other_env', 'missing_force', 'missing_torque'])
def test_reject_bad_commit(frames, fault):
    replay, snapshot, _ = frames[2]
    if fault == 'stale':
        snapshot = frames[1][1]
    elif fault == 'other_env':
        snapshot = {name: value.copy() for name, value in snapshot.items()}
        for name in reference.State._fields:
            snapshot[name][5, 1:] = snapshot[name][1, 1:]
    else:
        name = fault.removeprefix('missing_')
        replay = {**replay, name: np.zeros_like(replay[name])}
    with pytest.raises(AssertionError):
        _validate(replay, snapshot)


def _check_permissions(device):
    device.reset()
    state = adapter.read_state(device)
    for name in ('xpos', 'xquat', 'maximal_xpos', 'maximal_xquat', 'maximal_velocity', 'maximal_omega',
                 'maximal_mass', 'maximal_inertia', 'maximal_dt', 'maximal_joints', 'maximal_impulse'):
        value = device.read(name)[name]
        with pytest.raises(ValueError, match='not writable'):
            device.write(**{name: value})
    state['xquat'].fill(0)
    _same(device.read('maximal_xquat')['maximal_xquat'], _inputs(NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION)[1].xquat)
    with pytest.raises(ValueError, match='loads'):
        adapter.set_inputs(device, xpos=state['xpos'])


def test_history_without_intermediate_reads(history_maximal_joint_resident_integration):
    for name in numpy_ref.BINDING.writes:
        _same(history_maximal_joint_resident_integration['unobserved'][name], history_maximal_joint_resident_integration['out4'][name])


def test_single_environment_load(history_maximal_joint_resident_integration):
    baseline, actual = history_maximal_joint_resident_integration['baseline'], history_maximal_joint_resident_integration['loaded']
    others = np.arange(NENV_MAXIMAL_JOINT_RESIDENT_INTEGRATION) != 5
    for name in numpy_ref.BINDING.writes:
        _same(actual[name][others], baseline[name][others])
    for name in ('impulse', 'velocity', 'xpos'):
        assert not np.array_equal(actual[name][5], baseline[name][5])
