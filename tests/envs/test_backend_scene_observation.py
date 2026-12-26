import numpy as np
import pytest

from neuron_sim.envs.backend_scene_observation import SceneEntity, backend_scene_observation
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_view_step.static import STATE_AXES
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support.cases.joint_backend_scenarios import DT, MODEL

SCENE = '''<mujoco><worldbody>
  <geom type="plane" size="1 1 .1"/>
  <body name="base"><freejoint/><geom size=".2"/>
    <body name="arm" pos="0 0 .4"><joint type="ball"/><geom size=".1"/></body>
  </body>
  <body name="slider"><joint type="slide"/><geom size=".1"/></body>
</worldbody></mujoco>'''
ROBOT = SceneEntity('robot', ('qvel', 'xpos', 'qpos'), (1, 0), (2, 1))
SLIDER = SceneEntity('slider', ('time', 'qpos', 'qvel', 'xquat'), (2,), (3,))
DRIVE = SceneEntity('drive', ('qpos', 'qvel', 'time'), (0,))


def _publish(sim, frame, **options):
    count = sim._data.nenv
    options.setdefault('ready', np.ones(count, bool))
    return batch_view_step(sim._model, sim._data, nenv=count, frame=np.full(count, frame), **options)


def _scene(count, dtype=np.float32):
    sim = Sim(SCENE, count, dtype=dtype)
    for index, field in enumerate(('time', 'qpos', 'qvel', 'xpos', 'xquat', 'contact_frame'), 1):
        state = getattr(sim._data, field)
        state[:] = index * 10000 + np.arange(state.size).reshape(state.shape)
    return sim


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rebuild_scene(count, reverse, dtype):
    sim = _scene(count, dtype)
    snapshot = _publish(sim, 4)
    rows = np.r_[np.arange(count)[::-1], 0, count // 2]
    raw = snapshot.read(env_ids=rows)
    robot = np.column_stack((raw['qvel'][:, 1, :3], raw['qvel'][:, 0, :6], raw['xpos'][:, 2],
                             raw['xpos'][:, 1], raw['qpos'][:, 1, :4], raw['qpos'][:, 0, :7]))
    slider = np.column_stack((raw['time'], raw['qpos'][:, 2, 0], raw['qvel'][:, 2, 0], raw['xquat'][:, 3]))
    entities = (SLIDER, ROBOT) if reverse else (ROBOT, SLIDER)
    result = backend_scene_observation(snapshot, entities, env_ids=rows)
    _equal(result.values, np.hstack((slider, robot) if reverse else (robot, slider)))
    _equal(result.env_ids, rows)
    _equal(result.frame, np.full(len(rows), 4))
    assert result.valid.all()
    spans = [(span.entity, span.field, span.axis, span.object_id,
              span.columns.start, span.columns.stop) for span in result.spans]
    offset = 7 if reverse else 0
    assert spans[4 if reverse else 0] == ('robot', 'qvel', 'joint', 1, offset, offset + 3)
    assert spans[9 if reverse else 5] == ('robot', 'qpos', 'joint', 0, offset + 19, offset + 26)
    for span in result.spans:
        if span.field == 'qpos' and span.object_id == 1:
            _equal(result.values[:, span.columns], sim.read('qpos', env_ids=rows)['qpos'][:, 7:11])
    result.values[:] = -1
    result.frame[:] = 0
    _equal(snapshot.data.qpos, sim.read('qpos')['qpos'])
    _equal(snapshot.frame, np.full(count, 4))


def test_contact_slot_order_and_mask():
    sim = _scene(7)
    data = sim._data
    data.contact_cand[:] = 0
    data.contact_geom[:] = [1, 2]
    data.contact_dist[:] = -1
    data.contact_includemargin[:] = 0
    data.contact_cand[::2, 1] = -1
    entity = SceneEntity('contacts', ('contact_frame', 'contact_dist'), slot_ids=(1, 0, 1))
    result = backend_scene_observation(_publish(sim, 1), [entity])
    expected = data.contact_frame[:, [1, 0, 1]].reshape(7, 27)
    expected[::2, :9] = expected[::2, 18:] = 0
    active = np.ones((7, 3), bool)
    active[::2, ::2] = False
    _equal(result.values, np.hstack((expected, -active.astype(np.float32))))
    _equal(result.valid, np.hstack((active.repeat(9, axis=1), active)))


def test_empty_rows_preserve_layout():
    result = backend_scene_observation(_publish(_scene(1), 0), [ROBOT, SLIDER], env_ids=[])
    assert result.values.shape == result.valid.shape == (0, 33)
    assert result.spans[-1].columns == slice(29, 33)


def _read(snapshot, entity, rows=None):
    return snapshot.read(env_ids=rows, joint_ids=entity.joint_ids, body_ids=entity.body_ids, slot_ids=entity.slot_ids)


@pytest.mark.parametrize('key', ['env_ids', 'joint_ids', 'body_ids', 'qvel_adr', 'qpos_valid', 'xpos', 'frame'])
def test_corrupt_entity_view(key):
    snapshot = _publish(_scene(7), 3)
    views = {entity.name: _read(snapshot, entity) for entity in (SLIDER, ROBOT)}
    target = views['robot'][key]
    if key == 'frame':
        target[3] -= 1
    elif key == 'qpos_valid':
        target[0, 0, 0] = False
    elif target.ndim == 1:
        target[:] = target[::-1]
    else:
        target[:] = target[:, ::-1]
    with pytest.raises(ValueError, match=key):
        backend_scene_observation(snapshot, [ROBOT, SLIDER], views=views)


def test_spliced_field_under_current_tags():
    sim = _scene(7)
    old = _publish(sim, 3)
    sim._data.qvel[5] += 1
    current = _publish(sim, 4, previous=old)
    cached = _read(current, ROBOT)
    cached['qvel'] = _read(old, ROBOT)['qvel']
    with pytest.raises(ValueError, match='qvel'):
        backend_scene_observation(current, [ROBOT], views={'robot': cached})


def test_partial_publication_uses_one_frame_per_row():
    sim = Sim(SCENE, 7)
    sim.forward()
    old = _publish(sim, 5)
    before = sim.read('qpos', 'qvel', 'xpos')
    position = before['qpos'].copy()
    position[:, 0] = np.arange(1, 8, dtype=np.float32)
    sim.write(qpos=position, qvel=np.ones_like(before['qvel']))
    sim.forward()
    after = sim.read('qpos', 'qvel', 'xpos')
    versions = {field: (np.zeros(7, int), np.full(7, 6)) for field in STATE_AXES}
    versions['xpos'][1][2] = 5
    versions['qvel'][1][6] = 5
    current = _publish(sim, 6, previous=old, field_versions=versions)
    rows = [6, 1, 2, 0, 6]
    result = backend_scene_observation(current, [ROBOT, SLIDER], env_ids=rows)
    _equal(result.frame, np.array([5, 6, 5, 6, 5]))
    for index, row in enumerate(rows):
        state = before if row in (2, 6) else after
        _equal(result.values[index, 3:9], state['qvel'][row, :6])
        _equal(result.values[index, 12:15], state['xpos'][row, 1])
        _equal(result.values[index, 19:26], state['qpos'][row, :7])
        _equal(result.values[index, 28], state['qvel'][row, 9])


@pytest.mark.parametrize('count', [7, 129])
def test_reset_generation_and_held_neighbors(count):
    backend = JointBackend(MODEL, count)
    sim = backend.sim
    positions = np.arange(count, dtype=np.float32)[:, None]
    sim.write(qpos=positions)
    old = _publish(sim, 0)
    reset = [count - 1, 1]
    generation = np.zeros(count, np.int64)
    generation[reset] = 1
    sim.reset(env_ids=reset, qpos=positions[reset])
    pending = _publish(sim, 0, previous=old, generation=generation, ready=np.zeros(count, bool))
    with pytest.raises(ValueError, match='readable'):
        backend_scene_observation(pending, [DRIVE], env_ids=[0, 1])
    neighbors = [2, 0, 2]
    cached = {'drive': _read(old, DRIVE, neighbors)}
    held = backend_scene_observation(pending, [DRIVE], env_ids=neighbors, views=cached)
    _equal(held.values[:, :1], positions[neighbors])
    assert not held.committed.any()
    current = _publish(sim, 0, previous=pending, generation=generation)
    with pytest.raises(ValueError, match='generation'):
        backend_scene_observation(current, [DRIVE], views={'drive': _read(old, DRIVE)})
    result = backend_scene_observation(current, [DRIVE])
    _equal(result.generation, generation)
    _equal(result.committed, generation.astype(bool))
    _equal(result.values[:, :1], positions)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_mid_control_read(device):
    backend = JointBackend(MODEL, 7, device)
    ctrl = np.arange(1, 8, dtype=np.float32)[:, None]
    backend.set_control(ctrl)
    backend.write_data_to_sim()
    published = _publish(backend.sim, 0)
    backend.set_control(-ctrl)
    for step in (1, 2, 3):
        backend.step()
        held = backend_scene_observation(published, [DRIVE])
        _equal(held.values, np.column_stack((backend.joint_pos, backend.joint_vel, backend.time)))
        _equal(held.values, np.zeros((7, 3), np.float32))
        _equal(backend.sim.read('qvel')['qvel'], step * DT * ctrl)
    backend.refresh()
    current = _publish(backend.sim, 3, previous=published)
    result = backend_scene_observation(current, [DRIVE])
    _equal(result.values, np.column_stack((6 * DT**2 * ctrl, 3 * DT * ctrl, np.full(7, 3 * DT, np.float32))))
    _equal(result.values, np.column_stack((backend.joint_pos, backend.joint_vel, backend.time)))
    with pytest.raises(ValueError, match='frame'):
        backend_scene_observation(current, [DRIVE], views={'drive': _read(published, DRIVE)})
