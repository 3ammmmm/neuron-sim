"""Independent per-environment checks for scene selection and compact readback."""

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.envs.scene_step_extension import SceneStep
from neuron_sim.envs.gym_actuator_binding import ActionChannel, gym_action
from neuron_sim.envs.interface_scene_index import InterfaceSceneIndex
from neuron_sim.envs.backend_scene_observation import SceneEntity, backend_scene_observation
from neuron_sim.envs.joint_backend import JointBackend

MODEL = '''<mujoco><option timestep="0.125" gravity="0 0 0"/>
  <worldbody><body name="cart"><joint name="slide" type="slide"/>
    <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
  </body></worldbody><actuator><motor joint="slide"/></actuator></mujoco>'''


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('nenv,scene_ids,actions,observations', [
    (1, [0], [0], [0, 0]),
    (7, [5, 0, 2, 6], [2, 0, 3], [3, 1, 0, 2, 3]),
    (7, [], [], []),
    (129, [128, 4, 127, 0, 33, 128], [2, 3, 0], [5, 1, 3, 0, 2, 4]),
    (129, list(reversed(range(129))), list(range(129)), [*range(128, -1, -1), 0, 128]),
])
@pytest.mark.parametrize('interface', [GymBatch, Scene, JointBackend])
def test_action_and_observation_identity(interface, nenv, scene_ids, actions, observations):
    batch = interface(MODEL, nenv)
    initial = np.arange(nenv, dtype=np.float32)[:, None]
    batch.sim.write(qpos=initial)
    index = InterfaceSceneIndex(nenv, scene_ids)
    targets = index.action_targets(actions)
    request = index.observations(observations)
    values = np.arange(1, len(actions) + 1, dtype=np.float32)[:, None]
    expected_ctrl = np.zeros((nenv, 1), np.float32)
    for row, local in enumerate(actions):
        expected_ctrl[scene_ids[local], 0] = row + 1
    expected = np.array([(env + force / 64, force / 8)
                         for env, (force,) in enumerate(expected_ctrl)], np.float32)
    wanted = [scene_ids[local] for local in observations]

    if interface is GymBatch:
        ctrl = gym_action(batch, values, [ActionChannel(0, 0)], env_ids=targets)
        state, *_ = batch.step(ctrl)
        observed = state[request.env_ids]
    elif interface is Scene:
        api = SceneStep(batch)
        entity = batch.get_entity('cart')
        api.write({entity.name: {'ctrl': ([0], values)}}, env_ids=targets)
        batch.step()
        result = api.read([entity.name], env_ids=request.read_ids)
        state = result['entities'][entity.name]
        observed = np.hstack((state['qpos'], state['qvel']))[request.inverse]
        _equal(result['env_ids'][request.inverse], np.asarray(wanted, result['env_ids'].dtype))
    else:
        views.enable(batch.sim)
        ctrl = batch.ctrl
        ctrl[targets] = values
        batch.set_control(ctrl)
        batch.write_data_to_sim()
        batch.step()
        entity = SceneEntity('cart', ('qpos', 'qvel'), (0,))
        result = backend_scene_observation(views.snapshot(batch.sim), [entity], env_ids=request.read_ids[::-1])
        observed = result.values[request.readback_rows(result.env_ids)]

    _equal(batch.sim.read('ctrl')['ctrl'], expected_ctrl)
    _equal(request.local_ids, np.asarray(observations, np.intp))
    _equal(request.env_ids, np.asarray(wanted, np.intp))
    _equal(request.read_ids, np.asarray(sorted(set(wanted)), np.intp))
    _equal(observed, expected[wanted])


def test_overlapping_batches_keep_independent_inverses():
    ids = np.array([128, 3, 0, 127])
    first = InterfaceSceneIndex(129, ids)
    ids[:] = [3, 128, 127, 9]
    second = InterfaceSceneIndex(129, ids)
    saved = first.observations([2, 0, 1, 0])
    current = second.observations([1, 0, 3])
    _equal(first.action_targets(), np.array([128, 3, 0, 127]))
    _equal(second.action_targets([0, 1]), np.array([3, 128]))
    _equal(current.readback_rows([9, 128, 3]), np.array([1, 2, 0]))
    _equal(saved.readback_rows([3, 0, 128]), np.array([1, 2, 0, 2]))
    with pytest.raises(ValueError):
        saved.readback_rows(current.read_ids)


def test_overlapping_writes_and_historical_view():
    scene = Scene(MODEL, 129)
    api = SceneStep(scene)
    first = InterfaceSceneIndex(129, [128, 3, 0])
    second = InterfaceSceneIndex(129, [3, 127, 128])
    api.write({'cart': {'qpos': (None, [[10], [20], [30]])}}, env_ids=first.action_targets())
    saved = views.snapshot(scene.sim)
    api.write({'cart': {'qpos': (None, [[40], [50]])}}, env_ids=second.action_targets([1, 0]))
    request = first.observations([1, 0, 1, 2])
    for snapshot, expected in ((saved, [20, 10, 20, 30]), (views.snapshot(scene.sim), [50, 10, 50, 30])):
        result = snapshot.read(env_ids=request.read_ids, joint_ids=[0], body_ids=[], slot_ids=[])
        rows = request.readback_rows(result['env_ids'])
        _equal(result['qpos'][rows, 0, 0], np.array(expected, np.float32))
    state = api.read(['cart'], env_ids=second.observations().env_ids)
    _equal(state['entities']['cart']['qpos'][:, 0], np.array([50, 40, 10], np.float32))


@pytest.mark.parametrize('nenv,error', [(-1, ValueError), (True, TypeError), (3.0, TypeError)])
def test_invalid_batch_size(nenv, error):
    with pytest.raises(error):
        InterfaceSceneIndex(nenv, [])


@pytest.mark.parametrize('nenv', [0, 1, 129])
def test_default_and_empty_selections(nenv):
    index = InterfaceSceneIndex(nenv)
    _equal(index.action_targets(), np.arange(nenv))
    _equal(index.observations().inverse, np.arange(nenv))
    _equal(index.action_targets([]), np.empty(0, np.intp))
    _equal(index.observations([]).readback_rows([]), np.empty(0, np.intp))


@pytest.mark.parametrize('local', [None, [2, 2], [0, 2]])
def test_duplicate_global_writes_rejected_but_reads_repeat(local):
    index = InterfaceSceneIndex(7, [5, 1, 5])
    with pytest.raises(ValueError, match='duplicate'):
        index.action_targets(local)
    _equal(index.action_targets([1, 2]), np.array([1, 5]))
    _equal(index.observations().inverse, np.array([1, 0, 1]))


@pytest.mark.parametrize('ids,error', [
    ([-1], IndexError), ([3], IndexError), (np.array([2**64 - 1], np.uint64), IndexError),
    ([1, True], TypeError), ([1.5], TypeError), ([[1]], TypeError), (1, TypeError),
])
def test_invalid_indices(ids, error):
    with pytest.raises(error):
        InterfaceSceneIndex(3, ids)
    index = InterfaceSceneIndex(129, [128, 3, 0])
    with pytest.raises(error):
        index.action_targets(ids)
    with pytest.raises(error):
        index.observations(ids)


@pytest.mark.parametrize('returned', [[4], [4, 4], [1, 4, 5], [4, 0]])
def test_bad_readback_identity(returned):
    request = InterfaceSceneIndex(7, [4, 0, 1]).observations([2, 0, 2])
    with pytest.raises(ValueError):
        request.readback_rows(returned)
