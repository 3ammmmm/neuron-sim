"""Continuous public-step and scene entity replay on Trainium."""

from time import perf_counter

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_command_batch import SceneCommandBatch
from neuron_sim.envs.scene_control_transaction import ControlRequest, plan_control_transaction
from neuron_sim.envs.scene_entity_binding import bind_entities
from neuron_sim.envs.scene_entity_snapshot import scene_entity_snapshot
from neuron_sim.envs.scene_step_extension import SceneStep
from neuron_sim.runtime.loader import compile_source, put_model
from tests.support.cases.scene_sequence import JOINTS, MOTORS, SOURCE, reference, sequence
from tests.support.extension_case_runner import compare, digest, measure

pytestmark = pytest.mark.chip

SEGMENTS = ('actuation', 'integrate_euler')


def cases(capability, seed):
    if capability != 'scene':
        raise ValueError('expected scene')
    for size in (128, 129):
        trajectory = list(sequence(size, seed))
        yield dict(name=f'scene_{size}', capability=capability, source=SOURCE, nenv=size,
                   inputs=trajectory[0].inputs, outputs=tuple(trajectory[0].expected), reference=reference,
                   frames=[dict(ctrl=frame.inputs['ctrl']) if frame.writes else {} for frame in trajectory],
                   segments=SEGMENTS, models=dict.fromkeys(SEGMENTS, 'arm'))


def _check(view, frame, rows, version):
    assert_array_equal(view['env_ids'], rows)
    assert_array_equal(view['time'], frame.expected['time'][rows], strict=True)
    assert_array_equal(view['frame'], version)
    for name, columns in MOTORS.items():
        state = view['entities'][name]
        assert_array_equal(state['ctrl'], frame.expected['ctrl'][np.ix_(rows, columns)], strict=True)
        for field, values in frame.local[name].items():
            assert_array_equal(state[field], values[rows], strict=True, err_msg=f'{frame.label}.{name}.{field}')


def _warmed(size):
    api = SceneStep(Scene(SOURCE, size, device='trn'))
    api.scene.step()
    return api


def replay(api, size, seed):
    api.reset()
    trajectory = list(sequence(size, seed))
    api.write({name: {'qpos': (None, trajectory[0].inputs['qpos'][:, columns])}
               for name, columns in JOINTS.items()})
    version = api.read(JOINTS)['frame']
    rows = np.array([size - 1, 0, size // 2, size - 1])
    entities = [api.scene.get_entity(name) for name in (*JOINTS, 'left')]
    retained, samples = [], []
    for frame in trajectory:
        start = perf_counter()
        for edit in frame.writes:
            api.write({edit.entity: {'ctrl': ([edit.column], edit.values[:, None])}}, env_ids=edit.env_ids)
        entry = api.sim.read(*frame.inputs)
        for field, actual in entry.items():
            assert_array_equal(actual, frame.inputs[field], strict=True, err_msg=f'{frame.label}: {field}')
        sample = measure(api.sim, size, SEGMENTS)
        steps = sample['plan']['steps']
        assert steps[-1]['segment'].startswith('views_batch_view_step_')
        assert sum(step['segment'] == 'integrate_euler' for step in steps) == 1
        version = version + len(frame.writes) + 1
        full = api.read(JOINTS)
        subset = api.read(reversed(JOINTS), env_ids=rows)
        shared = scene_entity_snapshot(api.scene, entities, env_ids=rows)
        sample['interface_seconds'] = perf_counter() - start
        _check(full, frame, np.arange(size), version)
        _check(subset, frame, rows, version[rows])
        assert list(subset['entities']) == list(reversed(JOINTS))
        for entity, local in zip(entities, shared, strict=True):
            for field, expected in frame.local[entity.name].items():
                assert_array_equal(local[field], expected[rows], strict=True)
        shared[0]['qpos'].fill(-100)
        assert_array_equal(shared[-1]['qpos'], frame.local['left']['qpos'][rows], strict=True)
        subset['entities']['left']['qvel'].fill(-100)
        retained.append((full, frame, version))
        actual = api.sim.read(*frame.expected)
        sample['checks'] = compare(actual, frame.expected, reference(frame.inputs)[1], size)
        sample['label'] = frame.label
        sample['entry_sha256'] = {name: digest(value) for name, value in entry.items()}
        sample['publication'] = full['frame'].tolist()
        sample['entities'] = {name: {key: digest(value) for key, value in fields.items()}
                              for name, fields in full['entities'].items()}
        sample['launches'] = [dict(segment=step['segment'], **event) for step in sample.pop('plan')['steps']
                              for event in step['launches']]
        sample['resident'] = sample.pop('accounting')['totals']
        samples.append(sample)
    for full, frame, version in retained:
        _check(full, frame, np.arange(size), version)
    return samples


@pytest.fixture(scope='module', params=(1, 129))
def device(request):
    return _warmed(request.param), request.param


@pytest.mark.parametrize('seed', [0, 37])
def test_trajectory(device, seed):
    api, size = device
    samples = replay(api, size, seed)
    assert all(sample['interface_seconds'] >= sample['wall_seconds'] for sample in samples)


def test_reject_swapped_joint(device, monkeypatch):
    api, size = device
    read = api.read

    def swapped(*args, **kwargs):
        view = read(*args, **kwargs)
        left = view['entities']['left']
        left['qpos'] = left['qpos'][:, ::-1]
        return view

    monkeypatch.setattr(api, 'read', swapped)
    with pytest.raises(AssertionError, match='start.left.qpos'):
        replay(api, size, 11)


def test_conflict(device):
    api, size = device
    commands = SceneCommandBatch(api.sim)
    before = api.sim.read('ctrl', 'time')
    commands.begin(1)
    commands.stage(1, api.scene.get_entity('lift'), [[7]], env_ids=[0])
    left = api.scene.get_entity('left')
    commands.stage(1, left, [[2, 3]], env_ids=[size - 1])
    with pytest.raises(ValueError, match='conflicting control'):
        commands.stage(1, left, [[3]], env_ids=[size - 1], local_indices=[1])
    with pytest.raises(RuntimeError, match='no active batch'):
        commands.commit(1)
    for field, actual in api.sim.read(*before).items():
        assert_array_equal(actual, before[field], strict=True)


def test_tail_reset(device):
    api, size = device
    api.write({'lift': {'ctrl': (None, np.ones((size, 1), np.float32))}})
    api.scene.step()
    expected = api.sim.read('qpos', 'qvel', 'ctrl', 'time')
    api.reset([size - 1])
    for field, actual in api.sim.read(*expected).items():
        expected[field][-1] = 0
        assert_array_equal(actual, expected[field], strict=True)
    assert_array_equal(api.read(JOINTS)['time'], expected['time'], strict=True)


def test_shared_joint():
    model = compile_source(SOURCE.replace('</actuator>', '<motor joint="lx"/></actuator>'))
    api = SceneStep(Scene(model, 7, device='trn'))
    bindings = bind_entities(put_model(model), map(api.scene.get_entity, JOINTS), nenv=7)
    requests = [ControlRequest('left', [[2], [-1]], [6, 0], [0]),
                ControlRequest('left', [[3], [1]], [6, 0], [2])]
    with pytest.raises(ValueError, match='conflicting control'):
        plan_control_transaction(bindings, [*requests, requests[0]])
    ctrl = api.sim.read('ctrl')['ctrl']
    plan_control_transaction(bindings, requests).commit(ctrl)
    api.write({'left': {'ctrl': ([2, 0], ctrl[:, [5, 1]])}})
    api.scene.step()
    view = api.read(['left'])
    force = np.zeros((7, 2), np.float32)
    force[6, 0] = 5
    assert_array_equal(view['entities']['left']['qvel'], force / 64, strict=True)
    assert_array_equal(view['entities']['left']['qpos'], force / 4096, strict=True)
    assert_array_equal(view['entities']['left']['ctrl'], ctrl[:, [1, 4, 5]], strict=True)
    assert_array_equal(view['time'], np.full(7, 1 / 64, np.float32), strict=True)


def report_records(report):
    identity = {key: report[key] for key in ('capability', 'case_module', 'seed')}
    records = [dict(**identity, name=name, **case) for name, case in report['project_specific'].items()]
    aligned, tail = sorted(records, key=lambda record: record['nenv'])
    return dict(**tail, aligned=aligned, segment_records=report['segment_records'],
                entity_replay=report['entity_replay'])
