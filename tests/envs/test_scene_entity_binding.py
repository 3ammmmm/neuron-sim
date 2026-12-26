from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_entity_binding import bind_entities
from neuron_sim.runtime.loader import compile_source, put_model
from tests.support.cases.decimation_terminal_reference import MODEL, scenario
from tests.support.cases.scene_batch_scenarios import batch_actions, batch_model, named_columns, reference_frames

NAMES = ('right', 'linkage', 'left')


def _setup(reverse=False, nenv=5):
    model = batch_model(reverse)
    scene = Scene(model, nenv)
    bindings = bind_entities(put_model(model), map(scene.get_entity, NAMES), nenv=nenv)
    return model, scene, bindings


@pytest.mark.parametrize('reverse', [False, True])
def test_model_addresses(reverse):
    model, _, bindings = _setup(reverse)
    expected = named_columns(model)
    assert tuple(entity.name for entity in bindings.select()) == NAMES
    for entity in bindings.entities:
        for key, columns in expected[entity.name].items():
            assert getattr(entity, key + '_indices') == tuple(columns)
    linkage, = bindings.select('linkage')
    np.testing.assert_array_equal(linkage.control_columns([2, 0, 2]),
                                  [model.actuator(name).id for name in ('roll', 'flex', 'roll')])


@pytest.mark.parametrize('rows', [None, [4, 1, 4], [], np.array([3, 0], dtype=np.uint32)])
@pytest.mark.parametrize('names', [None, ('left', 'right', 'linkage', 'left'), ()])
def test_cartesian_read(rows, names):
    model, scene, bindings = _setup(True)
    batch = {key: np.arange(5 * width, dtype=np.float32).reshape(5, width) + offset
             for key, width, offset in [('qpos', model.nq, 100), ('qvel', model.nv, -100)]}
    scene.sim.write(**batch)
    states = bindings.read(**batch, env_ids=rows, entity_names=names)
    for name, state in zip(NAMES if names is None else names, states, strict=True):
        for key, expected in scene.get_entity(name).get_joint_state().items():
            np.testing.assert_array_equal(state[key], expected if rows is None else expected[rows], strict=True)
            assert not np.shares_memory(batch[key], state[key])
            state[key].fill(0)


@pytest.mark.parametrize('nenv,reverse', [(1, False), (5, True), (129, False)])
def test_control_replay(nenv, reverse):
    model, scene, bindings = _setup(reverse, nenv)
    columns = named_columns(model)
    for action, expected in reference_frames(model, nenv, batch_actions(nenv)):
        if action.reset:
            scene.sim.reset(env_ids=action.rows)
        elif action.steps:
            scene.step(action.steps)
        else:
            ctrl = scene.sim.read('ctrl')['ctrl']
            for name, update in action.updates.items():
                if 'ctrl' in update:
                    channels, values = update['ctrl']
                    bindings.write_ctrl(ctrl, name, values, env_ids=action.rows, channels=channels)
                else:
                    entity = scene.get_entity(name)
                    state = entity.get_joint_state()
                    for key, (local, values) in update.items():
                        state[key][np.ix_(action.rows, local)] = values
                    entity.set_joint_state(**state)
            scene.sim.write(ctrl=ctrl)
        actual = scene.sim.read('qpos', 'qvel', 'ctrl')
        for key, values in actual.items():
            np.testing.assert_array_equal(values, expected[key], strict=True, err_msg=action.label)
        states = bindings.read(actual['qpos'], actual['qvel'])
        for name, state in zip(NAMES, states, strict=True):
            for key in ('qpos', 'qvel'):
                np.testing.assert_array_equal(state[key], expected[key][:, columns[name][key]], strict=True)


def test_sample_hold_and_restart():
    logical = np.array([3, 6, 2, 4, 1, 5, 0])
    scene = Scene(MODEL, len(logical))
    bindings = bind_entities(put_model(compile_source(MODEL)), [scene.get_entity('cart')], nenv=len(logical))
    initial, actions, events = scenario(logical, 3)
    ctrl = initial.ctrl.copy()
    for event in events:
        rows = np.flatnonzero(event.sample)[::-1]
        bindings.write_ctrl(ctrl, 'cart', actions[rows, event.count[rows] - 1, None], env_ids=rows)
        np.testing.assert_array_equal(ctrl, event.advanced.ctrl, strict=True)
        if event.reset is not None:
            ctrl[event.terminal] = 0
            np.testing.assert_array_equal(ctrl, event.reset.ctrl, strict=True)


@pytest.mark.parametrize('nenv', [0, 3])
def test_empty_channels(nenv):
    source = '<mujoco><worldbody><body name="fixed"/></worldbody></mujoco>'
    scene = Scene(source, nenv)
    bindings = bind_entities(put_model(compile_source(source)), [scene.get_entity('fixed')], nenv=nenv)
    batch = np.empty((nenv, 0), np.float32)
    bindings.write_ctrl(batch, 'fixed', batch)
    state, = bindings.read(batch, batch)
    assert state['qpos'].shape == state['qvel'].shape == (nenv, 0)


@pytest.fixture
def setup_batch():
    return _setup()


def test_empty_updates_and_aliased_values(setup_batch):
    model, _, bindings = setup_batch
    ctrl = np.arange(5 * model.nu, dtype=np.float32).reshape(5, model.nu)
    original = ctrl.copy()
    bindings.write_ctrl(ctrl, 'linkage', np.empty((0, 3)), env_ids=[])
    bindings.write_ctrl(ctrl, 'linkage', np.empty((5, 0)), channels=[])
    np.testing.assert_array_equal(ctrl, original, strict=True)
    column = model.actuator('hoist').id
    bindings.write_ctrl(ctrl, 'left', ctrl[::-1, column:column + 1])
    original[:, column] = original[::-1, column].copy()
    np.testing.assert_array_equal(ctrl, original, strict=True)


@pytest.mark.parametrize('bad', [(-1,), (True,), (1.0,), (5,), None])
def test_invalid_declaration_indices(setup_batch, bad):
    model, scene, _ = setup_batch
    entity = replace(scene.get_entity('right'), ctrl_indices=bad)
    with pytest.raises((IndexError, ValueError)):
        bind_entities(put_model(model), [entity], nenv=5)


@pytest.mark.parametrize('name,field,other', [
    ('left', 'ctrl_indices', 'right'), ('right', 'qpos_indices', 'left'),
    ('left', 'qvel_indices', 'right'), ('right', 'qpos_indices', 'velocity'),
    ('linkage', 'ctrl_indices', 'reversed'),
])
def test_wrong_declaration(setup_batch, name, field, other):
    model, scene, _ = setup_batch
    entity = scene.get_entity(name)
    if other == 'velocity':
        columns = entity.qvel_indices
    elif other == 'reversed':
        columns = entity.ctrl_indices[::-1]
    else:
        columns = getattr(scene.get_entity(other), field)
    with pytest.raises(ValueError, match=field):
        bind_entities(put_model(model), [replace(entity, **{field: columns})], nenv=5)


@pytest.mark.parametrize('bad', [[-1], [5], [0, True], [1.5], [[1]], 1, np.array([], dtype=float)])
def test_invalid_indices(setup_batch, bad):
    _, scene, bindings = setup_batch
    batch = scene.sim.read('qpos', 'qvel')
    with pytest.raises((IndexError, ValueError)):
        bindings.read(**batch, env_ids=bad, entity_names=[])
    linkage, = bindings.select('linkage')
    with pytest.raises((IndexError, ValueError)):
        linkage.control_columns(bad)


@pytest.mark.parametrize('rows,channels', [([1, 1], [0]), ([1], [2, 2]), ([5], [0]), ([0], [3])])
def test_invalid_write_is_atomic(setup_batch, rows, channels):
    _, scene, bindings = setup_batch
    ctrl = scene.sim.read('ctrl')['ctrl']
    with pytest.raises((IndexError, ValueError)):
        bindings.write_ctrl(ctrl, 'linkage', np.ones((len(rows), len(channels))), env_ids=rows, channels=channels)
    np.testing.assert_array_equal(ctrl, 0)


def test_unknown_entity_and_shape(setup_batch):
    _, scene, bindings = setup_batch
    ctrl = scene.sim.read('ctrl')['ctrl']
    with pytest.raises(KeyError):
        bindings.select(['left', 'finger'])
    with pytest.raises(ValueError):
        bindings.write_ctrl(ctrl, 'linkage', np.ones((1, 3)))
    with pytest.raises(ValueError):
        bindings.read(ctrl, ctrl)
    np.testing.assert_array_equal(ctrl, 0)
