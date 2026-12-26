import numpy as np
import pytest

from neuron_sim.envs.backend_control_cycle import BackendControlCycle, ObservationSelection
from neuron_sim.envs.backend_scene_observation import SceneEntity
from neuron_sim.envs.backend_scene_publication import BackendScenePublication
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support.cases.joint_backend_scenarios import DT

MODEL = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
  <default><geom mass="1" size=".1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><joint type="slide"/><geom/></body>
    <body><joint type="slide"/><geom/></body>
  </worldbody></mujoco>'''
ENTITIES = (SceneEntity('right', ('qvel', 'time', 'qpos'), (1,)),
            SceneEntity('left', ('qpos', 'qvel'), (0,)))


def _snapshot(sim, frame, *, publish=batch_view_step, **options):
    count = sim._data.nenv
    options.setdefault('ready', np.ones(count, bool))
    return publish(sim._model, sim._data, nenv=count, frame=np.broadcast_to(frame, (count,)), **options)


def _selection(count, rows):
    return ObservationSelection(np.isin(np.arange(count), rows), np.zeros(count, bool))


def _views(snapshot, rows):
    return {entity.name: snapshot.read(env_ids=order, joint_ids=entity.joint_ids, body_ids=(), slot_ids=())
            for entity, order in zip(ENTITIES, (rows[::-1], rows), strict=True)}


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_decimated_scene(count):
    backend = JointBackend(MODEL, count)
    ids = np.arange(count)
    periods = 2 + ids % 3
    cycle = BackendControlCycle(count, periods)
    speed = (ids + 1).astype(np.float32)
    backend.sim.write(qvel=np.column_stack((speed, -2 * speed)))
    physical = _snapshot(backend.sim, 0)
    scene = BackendScenePublication(physical, ENTITIES)
    history = scene.read()
    for tick in range(1, 9):
        cycle.begin_step(cycle.due)
        backend.step()
        selection = cycle.finish_step()
        physical = _snapshot(backend.sim, tick, previous=physical)
        expected = tick - tick % periods
        due = expected == tick
        scene.publish(physical, selection, generation=np.zeros(count, int), frame=np.full(count, tick),
                      views=_views(physical, np.flatnonzero(due)))
        order = np.r_[ids[::-1], 0, count - 1]
        result = scene.read(order)
        time = expected.astype(np.float32) * DT
        values = np.column_stack((-2 * speed, time, -2 * speed * time, speed * time, speed))
        _equal(result.values, values[order])
        _equal(result.env_ids, order)
        _equal(result.frame, expected[order])
        _equal(result.committed, due[order])
        assert result.valid.all()
    _equal(history.frame, np.zeros(count, int))
    assert not history.values[:, 1:4].any()


@pytest.mark.parametrize('publish', [batch_view_step, pytest.param('kernel_snapshot', marks=pytest.mark.simulator)])
def test_distinct_completion_versions(publish):
    if publish == 'kernel_snapshot':
        from neuron_sim.io.state.batch_view_step.kernel import batch_view_step as kernel_snapshot

        publish = kernel_snapshot
    sim = Sim(MODEL, 7)
    initial = _snapshot(sim, 0, publish=publish)
    scene = BackendScenePublication(initial, ENTITIES)
    steps = np.array([5, 1, 2, 9, 3, 4, 7])
    clock = steps.astype(np.float32) * DT
    sim.write(qpos=np.column_stack((clock, -clock)), time=clock)
    current = _snapshot(sim, steps, publish=publish, previous=initial)
    rows = np.array([6, 3, 0, 2])
    scene.publish(current, _selection(7, rows), generation=np.zeros(7, int), frame=steps,
                  views=_views(current, rows))
    result = scene.read()
    _equal(result.frame, np.array([5, 0, 2, 9, 0, 0, 7]))
    _equal(result.values[rows, 1:4], np.column_stack((clock, -clock, clock))[rows])
    assert not result.values[[1, 4, 5]].any()


def test_terminal_then_pending_reset_and_reuse_frame():
    sim = Sim(MODEL, 3)
    cycle = BackendControlCycle(3, 4)
    scene = BackendScenePublication(_snapshot(sim, 0), ENTITIES)
    cycle.begin_step([0, 1, 2])
    sim.step()
    ended = np.array([True, False, True])
    terminal = _snapshot(sim, 1)
    scene.publish(terminal, cycle.finish_step(ended), generation=np.zeros(3, int), frame=np.ones(3, int))
    last = scene.read()
    _equal(last.committed, ended)
    _equal(last.values[:, 1], ended.astype(np.float32) * DT)
    sim.reset(env_ids=[2], qpos=np.array([[4, 5]], np.float32))
    epoch = np.array([0, 0, 1])
    steps = np.array([1, 1, 0])
    pending = _snapshot(sim, steps, generation=epoch, previous=terminal, ready=np.zeros(3, bool))
    scene.publish(pending, _selection(3, []), generation=epoch, frame=steps)
    with pytest.raises(ValueError, match='readable'):
        scene.read([1, 2])
    _equal(scene.read([1, 0]).frame, np.array([0, 1]))
    assert not scene.read([0, 1]).committed.any()
    fresh = _snapshot(sim, steps, generation=epoch, previous=pending)
    scene.publish(fresh, _selection(3, [2]), generation=epoch, frame=steps)
    _equal(scene.read().generation, epoch)
    _equal(scene.read([2]).values, np.array([[0, 0, 5, 4, 0]], np.float32))
    _equal(last.frame, np.array([1, 0, 1]))
    with pytest.raises(ValueError, match='generation'):
        scene.publish(terminal, _selection(3, [2]), generation=np.zeros(3, int), frame=np.ones(3, int))


@pytest.mark.parametrize('fault', ['missing', 'extra', 'duplicate', 'wrong_env', 'swap', 'old', 'splice', 'joint'])
def test_invalid_object_rejected_before_commit(fault):
    sim = Sim(MODEL, 7)
    first = _snapshot(sim, 0)
    scene = BackendScenePublication(first, ENTITIES)
    sim.write(qpos=np.arange(14, dtype=np.float32).reshape(7, 2))
    current = _snapshot(sim, 2)
    rows = np.array([6, 1, 4])
    views = _views(current, rows)
    left = views['left']
    if fault == 'missing':
        del views['left']
    elif fault == 'extra':
        views['third'] = left
    elif fault == 'duplicate':
        left['env_ids'][0] = 1
    elif fault == 'wrong_env':
        left['env_ids'][0] = 3
    elif fault == 'swap':
        left['qpos'] = left['qpos'][::-1]
    elif fault == 'old':
        views['left'] = _views(first, rows)['left']
    elif fault == 'splice':
        left['qpos'][0] = 0
    else:
        left['joint_ids'][0] = 1
    selection = _selection(7, rows)
    tags = dict(generation=np.zeros(7, int), frame=np.full(7, 2))
    with pytest.raises(ValueError):
        scene.publish(current, selection, views=views, **tags)
    assert not scene.read().values.any()
    assert scene.read().committed.all()
    scene.publish(current, selection, views=_views(current, rows), **tags)
    _equal(scene.read(rows).values[:, 3], (2 * rows).astype(np.float32))


@pytest.mark.parametrize('fault', ['previous', 'future', 'held', 'duplicate', 'generation'])
def test_wrong_physics_completion(fault):
    sim = Sim(MODEL, 3)
    initial = _snapshot(sim, 0)
    scene = BackendScenePublication(initial, ENTITIES)
    steps = np.array([3, 5, 7])
    tags = dict(generation=np.zeros(3, int), frame=steps)
    selection = _selection(3, [2, 0])
    current = _snapshot(sim, steps)
    if fault == 'duplicate':
        scene.publish(current, _selection(3, [2]), **tags)
    elif fault == 'held':
        current = _snapshot(sim, steps + 1, previous=current, ready=np.array([True, True, False]))
        tags['frame'] = current.frame
    elif fault == 'generation':
        tags['generation'][2] = 1
    else:
        steps[2] += 1 if fault == 'previous' else -1
    with pytest.raises(ValueError):
        scene.publish(current, selection, **tags)
    assert scene.read().frame[0] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_read_isolation_and_empty_selection(dtype):
    sim = Sim(MODEL, 2, dtype=dtype)
    scene = BackendScenePublication(_snapshot(sim, 0), ENTITIES)
    assert scene.read([]).values.shape == (0, 5)
    result = scene.read([1, 1])
    result.values[0] = 9
    result.frame[:] = 8
    result.valid[:] = False
    _equal(result.values[1], np.zeros(5, dtype))
    _equal(scene.read().values, np.zeros((2, 5), dtype))
    assert scene.read().valid.all()
    assert not scene.read().frame.any()


def test_body_and_contact_validity_held_together():
    sim = Sim('''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
              <body><freejoint/><geom size=".1"/></body></worldbody></mujoco>''', 2)
    entities = (SceneEntity('body', ('xpos',), body_ids=(1,)),
                SceneEntity('slot', ('contact_dist',), slot_ids=(0,)))
    sim._data.contact_cand[:, 0] = 0
    sim._data.contact_geom[:, 0] = [0, 1]
    sim._data.contact_dist[:, 0] = -1
    sim._data.xpos[:, 1] = 2
    scene = BackendScenePublication(_snapshot(sim, 0), entities)
    sim._data.contact_dist[:, 0] = 1
    sim._data.xpos[:, 1] = 3
    scene.publish(_snapshot(sim, 1), _selection(2, [1]), generation=np.zeros(2, int), frame=np.ones(2, int))
    result = scene.read()
    _equal(result.values, np.array([[2, 2, 2, -1], [3, 3, 3, 0]], np.float32))
    _equal(result.valid[:, -1], np.array([True, False]))
