"""Indexed publication checked against C world poses and a separate pose export stream.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, step_extension
from neuron_sim.io.reset import reset_pose_publication as poses
from neuron_sim.render.export import step_pose_export as export
from neuron_sim.sim import Sim
from neuron_sim.render.export.render_pose_export.reference import RenderPosePublisher
from tests.support.cases.pose_export_step_reference import DT, initial_state, scene


def _values(model, ids, generation, dtype):
    order = np.argsort([model.joint(name).id for name in ('travel', 'turn', 'roll')])
    return tuple(value[:, order].astype(dtype) for value in initial_state(ids, generation))


def _reference(model, engine, qpos, time):
    sources = []
    for position, stamp in zip(qpos, time, strict=True):
        source = mujoco.MjData(model)
        source.qpos[:] = position
        source.time = stamp
        mujoco.mj_fwdPosition(model, source)
        sources.append(source)
    return loader.put_data(model, sources, engine, dtype=np.float64)


def _check(actual, expected, model, keys):
    offsets = {'body': 0, 'geom': model.nbody, 'cam': model.nbody + model.ngeom}
    identities = []
    for kind, index in keys:
        obj = getattr(model, kind)(index)
        body = index if kind == 'body' else int(obj.bodyid[0])
        identities.append((offsets[kind] + index, kind, index, obj.name, body, True))
    assert actual.objects == expected.objects == tuple(identities)
    for name in ('generation', 'frame', 'updated', 'time'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    matrices = poses.world_transforms(actual)
    assert matrices.shape == (*actual.xpos.shape[:2], 4, 4)
    np.testing.assert_array_equal(matrices[..., :3, 3], actual.xpos)
    np.testing.assert_array_equal(matrices[..., :3, :3], actual.xmat)
    np.testing.assert_array_equal(matrices[..., 3, :], np.broadcast_to([0, 0, 0, 1], matrices[..., 3, :].shape))
    maximum = 0.
    for name in ('xpos', 'xmat'):
        value, target = getattr(actual, name), getattr(expected, name)
        ratio = np.abs(value - target) / ((1 + np.abs(target)) * 16 * np.finfo(value.dtype).eps)
        maximum = max(maximum, ratio.max(initial=0))
        assert np.all(ratio <= 1), (name, ratio.max())
    return maximum


def _same_bytes(frame, saved):
    assert frame.objects == saved.objects
    for actual, expected in zip(frame[1:], saved[1:], strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('device,dtype', [('reference', np.float32), ('reference', np.float64),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
@pytest.mark.parametrize('nenv,reverse', [(1, False), (7, True), (129, False)])
def test_endpoints(device, dtype, nenv, reverse, record_property):
    model = mujoco.MjModel.from_xml_string(scene(reverse))
    sim = Sim(model, nenv=nenv, dtype=dtype, device=device)
    keys = [(kind, index) for kind in ('body', 'geom', 'cam') for index in range(getattr(model, 'n' + kind))]
    if reverse:
        keys = keys[1::2] + keys[::2][::-1]
    envs = np.arange(nenv)
    qpos, qvel = _values(model, envs, 0, dtype)
    sim.reset(qpos=qpos, qvel=qvel)
    export.enable(sim, keys if reverse else None)
    sim.step()
    qpos += DT * qvel
    time = np.full(nenv, DT)
    engine = loader.put_model(model)
    source = _reference(model, engine, qpos, time)
    publisher = RenderPosePublisher(engine, source, keys)
    generation = np.zeros(nenv, np.int64)
    number = np.ones(nenv, np.int64)
    before = export.read(sim)
    saved = type(before)(before.objects, *(field.copy() for field in before[1:]))
    maximum = _check(before, publisher.publish(source, number, generation), model, keys)
    carry = step_extension.read_state(sim)
    ids = np.r_[envs[::-3], nenv - 1]
    positions, velocities = _values(model, np.arange(len(ids)) + 5, 2, dtype)
    winner = np.full(nenv, -1)
    for request, row in enumerate(ids):
        winner[row] = request
        qpos[row], qvel[row] = positions[request], velocities[request]
    mask = winner >= 0
    generation[mask], number[mask], time[mask] = 1, 0, 0
    selected, order = poses.reset(sim, ids, qpos=positions, qvel=velocities)
    np.testing.assert_array_equal(selected, mask)
    np.testing.assert_array_equal(order, winner)
    actual = export.read(sim)
    expected = publisher.publish(_reference(model, engine, qpos, time), number, generation, reset_ids=ids)
    maximum = max(maximum, _check(actual, expected, model, keys))
    for name, value in step_extension.read_state(sim).items():
        if name != 'pose_updated':
            assert value[~mask].tobytes() == carry[name][~mask].tobytes(), name
    for name, value in zip(('qpos', 'qvel', 'time'), (qpos, qvel, time), strict=True):
        np.testing.assert_array_equal(sim.read(name)[name], value)
    read_ids = np.r_[envs[::-1], 0]
    repeated = export.read(sim, read_ids)
    for field, full in zip(repeated[1:], actual[1:], strict=True):
        np.testing.assert_array_equal(field, full[read_ids])
        field.fill(0)
    _same_bytes(export.read(sim), actual)
    sim.step()
    number += 1
    source = _reference(model, engine, qpos + DT * qvel, time + DT)
    maximum = max(maximum, _check(export.read(sim), publisher.publish(source, number, generation), model, keys))
    _same_bytes(before, saved)
    _check(actual, expected, model, keys)
    record_property('max_ratio', float(maximum))


@pytest.mark.parametrize('nenv,keys', [(0, None), (7, []), (7, [('geom', 2)]), (129, [('cam', 1)])])
def test_empty_and_full_selection(nenv, keys):
    sim = Sim(mujoco.MjModel.from_xml_string(scene()), nenv=nenv)
    export.enable(sim, keys)
    before = export.read(sim)
    selected, winner = poses.reset(sim, [])
    assert not selected.any() and np.all(winner == -1)
    _same_bytes(export.read(sim), before)
    poses.reset(sim)
    current = export.read(sim)
    np.testing.assert_array_equal(current.generation, np.ones(nenv))
    np.testing.assert_array_equal(current.frame, np.zeros(nenv))
    assert current.objects == before.objects
    assert poses.world_transforms(current).shape == (nenv, len(before.objects), 4, 4)


@pytest.mark.parametrize('source', ['keyframe', 'initial', 'default'])
def test_repeated_reset_sources(source):
    xml = scene().replace('</mujoco>', '<keyframe><key time="2" qpos=".75 -.5 1"/></keyframe></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    sim = Sim(model, nenv=3)
    keys = [('cam', 1), ('body', 1), ('geom', 0), ('body', 4)]
    export.enable(sim, keys)
    sim.step()
    initial = sim._data.replace(qpos=np.arange(9, dtype=np.float32).reshape(3, 3) / 8)
    options = {'keyframe': {'keyframe': 0}, 'initial': {'initial': initial}, 'default': {}}[source]
    poses.reset(sim, [1, 0], qpos=np.ones((2, 3), np.float32))
    poses.reset(sim, [2, 1], **options)
    frame = export.read(sim)
    np.testing.assert_array_equal(frame.generation, [1, 2, 1])
    np.testing.assert_array_equal(frame.updated, [False, True, True])
    np.testing.assert_array_equal(frame.frame, 0)
    qpos = np.ones((3, 3))
    qpos[1:] = {'keyframe': model.key_qpos[0], 'initial': initial.qpos[1:], 'default': model.qpos0}[source]
    stamp = {'keyframe': 2, 'initial': DT, 'default': 0}[source]
    data = _reference(model, sim._model, qpos, [0, stamp, stamp])
    publisher = RenderPosePublisher(sim._model, data, keys)
    reference = publisher.publish(data, np.zeros(3, int), np.zeros(3, int))
    _check(frame, reference._replace(generation=np.array([1, 2, 1]), updated=np.array([False, True, True])),
           model, keys)


def test_unpublished_neighbor_and_object_identity():
    model = mujoco.MjModel.from_xml_string(scene())
    sim = Sim(model, nenv=3)
    export.enable(sim)
    old = export.read(sim, [0, 2])
    sim.write(qpos=np.ones((3, 3), np.float32))
    poses.reset(sim, [1])
    _same_bytes(export.read(sim, [0, 2]), old._replace(updated=np.zeros(2, bool)))
    other = Sim(mujoco.MjModel.from_xml_string(scene(True)), nenv=3)
    export.enable(other)
    with pytest.raises(ValueError, match='another model'):
        poses.republish(other._model, sim._data, np.ones(3, bool), device='reference')
    with pytest.raises(ValueError, match='another model'):
        poses.reset(sim, [1], initial=other._data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_name_and_equivalent_quaternions(dtype):
    xml = '''<mujoco><worldbody><body name="rig"><freejoint/>
        <geom name="rig" size=".1" pos="1 2 3" rgba="1 0 0 0"/>
        <camera name="rig" pos="-1 0 2"/></body></worldbody></mujoco>'''
    sim = Sim(mujoco.MjModel.from_xml_string(xml), nenv=2, dtype=dtype)
    export.enable(sim, [('cam', 0), ('geom', 0), ('body', 1)])
    qpos = np.array([[2, -1, 3, .5, .5, .5, .5], [2, -1, 3, -.5, -.5, -.5, -.5]], dtype=dtype)
    poses.reset(sim, qpos=qpos)
    frame = export.read(sim)
    assert frame.objects == ((3, 'cam', 0, 'rig', 1, True), (2, 'geom', 0, 'rig', 1, False),
                             (1, 'body', 1, 'rig', 1, True))
    matrices = poses.world_transforms(frame)
    np.testing.assert_array_equal(matrices[0], matrices[1])
    for slot, origin in enumerate(([4, -2, 3], [5, 0, 5], [2, -1, 3])):
        np.testing.assert_array_equal(matrices[0, slot, :3, 3], origin)
        np.testing.assert_array_equal(matrices[0, slot, :3, :3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    matrices.fill(0)
    _same_bytes(frame, export.read(sim))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_version_carry(device):
    sim = Sim(mujoco.MjModel.from_xml_string(scene()), nenv=2, device=device)
    export.enable(sim)
    sim._data.pose_generation.view(np.int64)[:, 0] = [2**32 - 1, 2**40]
    sim._data.pose_frame.view(np.int64)[:, 0] = [2**42, 2**34]
    poses.reset(sim, [0, 0])
    frame = export.read(sim)
    np.testing.assert_array_equal(frame.generation, [2**32, 2**40])
    np.testing.assert_array_equal(frame.frame, [0, 2**34])


@pytest.mark.parametrize('failure', ['overflow', 'invalid_id', 'invalid_shape', 'disabled'])
def test_atomic_rejection(failure):
    sim = Sim(mujoco.MjModel.from_xml_string(scene()), nenv=3)
    if failure != 'disabled':
        export.enable(sim)
    if failure == 'overflow':
        sim._data.pose_generation.view(np.int64)[1] = np.iinfo(np.int64).max
    data = sim._data
    original = {name: value.tobytes() for name, value in vars(data).items() if isinstance(value, np.ndarray)}
    ids = [1, 3] if failure == 'invalid_id' else [1]
    positions = np.ones((2 if failure == 'invalid_shape' else len(ids), 3), np.float32)
    with pytest.raises({'overflow': OverflowError, 'invalid_id': IndexError}.get(failure, ValueError)):
        poses.reset(sim, ids, qpos=positions)
    assert sim._data is data
    for name, saved in original.items():
        assert getattr(data, name).tobytes() == saved, name
