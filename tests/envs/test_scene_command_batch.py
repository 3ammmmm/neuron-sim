from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_command_batch import SceneCommandBatch
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support.cases.scene_batch_scenarios import batch_actions, batch_model, named_columns


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _ctrl(scene):
    return scene.sim.read('ctrl')['ctrl']


@pytest.fixture
def setup_batch():
    scene = Scene(batch_model(), 3)
    batch = SceneCommandBatch(scene.sim)
    batch.begin(7)
    return scene, batch


@pytest.mark.parametrize('nenv,reverse', [(1, False), (3, True), (129, False), (129, True)])
def test_interleaved_targets(nenv, reverse):
    model = batch_model(reverse)
    scene = Scene(model, nenv)
    columns = named_columns(model)
    batch = SceneCommandBatch(scene.sim)
    expected = np.zeros((nenv, model.nu), np.float32)
    actions = [action for action in batch_actions(nenv) if 'targets' in action.label]
    assert len(actions) == 2
    for step, action in enumerate(actions):
        before = expected.copy()
        state = scene.sim.read('qpos', 'qvel', 'time')
        batch.begin(step)
        with patch.object(scene.sim, 'write', wraps=scene.sim.write) as write:
            for name, update in action.updates.items():
                local, values = update['ctrl']
                batch.stage(step, scene.get_entity(name), values, env_ids=action.rows, local_indices=local)
                for index, row in enumerate(action.rows):
                    for offset, channel in enumerate(local):
                        expected[row, columns[name]['ctrl'][channel]] = values[index, offset]
                _equal(_ctrl(scene), before)
            write.assert_not_called()
            batch.commit(step)
            write.assert_called_once()
        _equal(_ctrl(scene), expected)
        for field, value in scene.sim.read(*state).items():
            _equal(value, state[field])
        if step == 0:
            scene.step()


def _snapshot(scene, nenv, frame, previous=None):
    return batch_view_step(scene.sim._model, scene.sim._data, nenv=nenv, frame=np.full(nenv, frame),
                           ready=np.ones(nenv, bool), previous=previous)


def test_physical_step_and_published_rows():
    model = batch_model(True)
    scene = Scene(model, 129)
    old = _snapshot(scene, 129, 0)
    batch = SceneCommandBatch(scene.sim)
    batch.begin(0)
    batch.stage(0, scene.get_entity('left'), [[4], [-2]], env_ids=[128, 0])
    batch.stage(0, scene.get_entity('right'), [[-8]], env_ids=[0])
    batch.commit(0)
    scene.step()
    current = _snapshot(scene, 129, 1, old)
    joints = [model.joint(name).id for name in ('push', 'lift')]
    view = current.read(env_ids=[128, 1, 0], joint_ids=joints)
    dt = np.float32(model.opt.timestep)
    force = np.array([[0, 4], [0, 0], [-8, -2]], np.float32)
    _equal(view['qvel'][:, :, 0], force * dt)
    _equal(view['qpos'][:, :, 0], force * dt * dt)
    _equal(view['time'], np.full(3, dt, np.float32))
    _equal(old.data.qvel, np.zeros((129, model.nv), np.float32))
    _equal(old.data.time, np.zeros(129, np.float32))


def test_disjoint_cells_and_input_ownership(setup_batch):
    scene, batch = setup_batch
    entity = scene.get_entity('linkage')
    rows = np.array([2, 0])
    local = np.array([2, 0])
    values = np.array([[3, 4], [5, 6]], np.float64)
    batch.stage(7, entity, values, env_ids=rows, local_indices=local)
    rows[:] = local[:] = values[:] = 0
    batch.stage(7, scene.get_entity('left'), [[1], [2], [3]])
    batch.stage(7, entity, [[7, 8, 9]], env_ids=[1])
    batch.stage(7, entity, [[-1], [-2]], env_ids=[0, 2], local_indices=[1])
    scene.set_controls({'right': [[10], [20], [30]]})
    batch.commit(7)
    _equal(_ctrl(scene), np.array([[6, 10, -1, 1, 5], [7, 20, 8, 2, 9], [4, 30, -2, 3, 3]], np.float32))


@pytest.mark.parametrize('values,rows,local,error', [
    ([1], [0], [0], ValueError),
    ([[1]], None, [0], ValueError),
    ([[1]], [0], None, ValueError),
    ([[True]], [0], [0], TypeError),
    ([[1j]], [0], [0], TypeError),
    ([['1']], [0], [0], TypeError),
    ([[np.inf]], [0], [0], ValueError),
    ([[np.nan]], [0], [0], ValueError),
    ([[1e100]], [0], [0], ValueError),
    ([[1]], [3], [0], IndexError),
    ([[1]], [-1], [0], IndexError),
    ([[1]], [0.5], [0], TypeError),
    ([[1]], [[0]], [0], TypeError),
    ([[1]], [0], [True], TypeError),
    ([[1]], [0], [3], IndexError),
    ([[1], [2]], [1, 1], [0], ValueError),
    ([[1, 2]], [0], [2, 2], ValueError),
])
def test_bad_tail_cancels_whole_batch_and_allows_retry(setup_batch, values, rows, local, error):
    scene, batch = setup_batch
    baseline = np.arange(15, dtype=np.float32).reshape(3, 5)
    scene.sim.write(ctrl=baseline)
    with patch.object(scene.sim, 'write', wraps=scene.sim.write) as write:
        batch.stage(7, scene.get_entity('left'), [[-3]], env_ids=[1])
        batch.stage(7, scene.get_entity('right'), [[-4]], env_ids=[2])
        with pytest.raises(error):
            batch.stage(7, scene.get_entity('linkage'), values, env_ids=rows, local_indices=local)
        with pytest.raises(RuntimeError):
            batch.commit(7)
        write.assert_not_called()
    _equal(_ctrl(scene), baseline)
    batch.begin(7)
    batch.stage(7, scene.get_entity('right'), [[42]], env_ids=[0])
    batch.commit(7)
    baseline[0, 1] = 42
    _equal(_ctrl(scene), baseline)


@pytest.mark.parametrize('alias', [False, True])
def test_overlap_by_global_cell(setup_batch, alias):
    scene, batch = setup_batch
    entity = scene.get_entity('linkage')
    batch.stage(7, entity, [[1, 2]], env_ids=[2], local_indices=[2, 0])
    if alias:
        entity = replace(entity, name='alias', ctrl_indices=(4, 2, 0))
    with pytest.raises(ValueError, match='conflict'):
        batch.stage(7, entity, [[4, 3], [2, 1]], env_ids=[1, 2], local_indices=[0, 2])
    with pytest.raises(RuntimeError):
        batch.commit(7)
    _equal(_ctrl(scene), np.zeros((3, 5), np.float32))


def test_foreign_sim_rejected(setup_batch):
    scene, batch = setup_batch
    other = Scene(batch_model(), 3)
    batch.stage(7, scene.get_entity('left'), [[2]], env_ids=[1])
    with pytest.raises(ValueError):
        batch.stage(7, other.get_entity('right'), [[3]], env_ids=[2])
    with pytest.raises(RuntimeError):
        batch.commit(7)
    for target in (scene, other):
        _equal(_ctrl(target), np.zeros((3, 5), np.float32))


def test_abort_and_duplicate_commit(setup_batch):
    scene, batch = setup_batch
    batch.stage(7, scene.get_entity('left'), [[9]], env_ids=[0])
    with pytest.raises(RuntimeError):
        batch.begin(8)
    batch.abort()
    with pytest.raises(RuntimeError):
        batch.commit(7)
    batch.begin(7)
    batch.stage(7, scene.get_entity('right'), [[3]], env_ids=[2])
    batch.commit(7)
    scene.set_controls({'right': [[1], [2], [4]]})
    with pytest.raises(RuntimeError):
        batch.commit(7)
    for step in (6, 7):
        with pytest.raises(ValueError):
            batch.begin(step)
    expected = np.zeros((3, 5), np.float32)
    expected[:, 1] = [1, 2, 4]
    _equal(_ctrl(scene), expected)


def test_publish_failure_requires_fresh_retry(setup_batch):
    scene, batch = setup_batch
    batch.stage(7, scene.get_entity('left'), [[1]], env_ids=[1])
    with patch.object(scene.sim, 'write', side_effect=ValueError('write rejected')):
        with pytest.raises(ValueError, match='write rejected'):
            batch.commit(7)
    with pytest.raises(RuntimeError):
        batch.commit(7)
    batch.begin(7)
    batch.stage(7, scene.get_entity('left'), [[5]], env_ids=[0])
    batch.commit(7)
    expected = np.zeros((3, 5), np.float32)
    expected[0, 3] = 5
    _equal(_ctrl(scene), expected)


@pytest.mark.parametrize('operation', ['stage', 'commit', 'advance', 'reset'])
def test_cross_step_residue(setup_batch, operation):
    scene, batch = setup_batch
    if operation == 'reset':
        batch.abort()
        scene.step()
        batch.begin(7)
    batch.stage(7, scene.get_entity('left'), [[5]], env_ids=[2])
    if operation == 'stage':
        with pytest.raises(ValueError):
            batch.stage(8, scene.get_entity('right'), [[6]], env_ids=[2])
    elif operation == 'commit':
        with pytest.raises(ValueError):
            batch.commit(8)
    else:
        if operation == 'advance':
            scene.step()
        else:
            scene.sim.reset(env_ids=[2])
        with pytest.raises(RuntimeError, match='time'):
            batch.commit(7)
    batch.begin(8)
    batch.commit(8)
    _equal(_ctrl(scene), np.zeros((3, 5), np.float32))


@pytest.mark.parametrize('nenv', [0, 3])
def test_empty_selection_no_write(nenv):
    scene = Scene(batch_model(), nenv)
    batch = SceneCommandBatch(scene.sim)
    batch.begin(0)
    batch.stage(0, scene.get_entity('left'), np.empty((0, 1)), env_ids=[])
    batch.stage(0, scene.get_entity('right'), np.empty((nenv, 0)), local_indices=[])
    with patch.object(scene.sim, 'write', wraps=scene.sim.write) as write:
        batch.commit(0)
        write.assert_not_called()
