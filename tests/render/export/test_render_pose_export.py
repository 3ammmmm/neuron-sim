"""Independent rigid transforms and per-environment publication checks.

The kernel tests check all carry and snapshot ports through the same physical program at both levels.
"""

from dataclasses import fields

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.export.render_pose_export.static import scene_objects
from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.render.export.render_pose_export.reference import RenderPosePublisher
from neuron_sim.render.export.render_pose_export import static as shared
from neuron_sim.render.export.render_pose_export import reference as numpy_ref
from tests.sensors.observation.test_orientation_history_view import _compile

XML = """<mujoco><worldbody>
  <geom size=".1"/>
  <body name="rig"><freejoint/>
    <geom name="rig" size=".1" pos=".2 -.4 .1" quat=".8 .2 .3 -.1" rgba="1 0 0 0"/>
    <camera name="track" mode="track" pos="1 2 3" resolution="8 6"/>
    <body pos="-.3 .5 .2" quat=".9 .1 -.2 .3">
      <geom size=".2" pos=".1 .3 -.2" quat=".7 -.3 .1 .4"/>
      <camera name="eye" pos="-.2 .1 .4" quat=".6 .4 -.2 -.3" resolution="8 6"/>
    </body>
  </body>
</worldbody></mujoco>"""

OBJECTS = (
    (0, 'body', 0, 'world', 0, True), (1, 'body', 1, 'rig', 1, True), (2, 'body', 2, '', 2, True),
    (3, 'geom', 0, '', 0, True), (4, 'geom', 1, 'rig', 1, False), (5, 'geom', 2, '', 2, True),
    (6, 'cam', 0, 'track', 1, True), (7, 'cam', 1, 'eye', 2, True),
)
ORDER = [7, 4, 2, 6, 0, 5, 3, 1]
FIELDS = ('time', 'xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


def scene(dtype, nenv):
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML)).cast(dtype)
    return model, loader.make_data(model, nenv, dtype=dtype)


def refresh(model, data, step):
    rng = np.random.default_rng(901 + step)
    data.qpos[:] = rng.uniform(-1, 1, data.qpos.shape)
    data.qpos[:, 3:] /= np.linalg.norm(data.qpos[:, 3:], axis=1, keepdims=True)
    data.time[:] = step + np.arange(data.nenv) / 256
    return camlight.run(model, kinematics.run(model, data))


def transform(pos, quat):
    result = np.eye(4)
    quat = np.asarray(quat, dtype=np.float64)
    result_mat = np.empty(9)
    mujoco.mju_quat2Mat(result_mat, quat / np.linalg.norm(quat))
    result[:3, :3] = result_mat.reshape(3, 3)
    result[:3, 3] = pos
    return result


def reference(qpos):
    rig = transform(qpos[:3], qpos[3:])
    child = rig @ transform([-.3, .5, .2], [.9, .1, -.2, .3])
    hidden = rig @ transform([.2, -.4, .1], [.8, .2, .3, -.1])
    tip = child @ transform([.1, .3, -.2], [.7, -.3, .1, .4])
    track = transform(qpos[:3].astype(float) + [1, 2, 3], [1, 0, 0, 0])
    eye = child @ transform([-.2, .1, .4], [.6, .4, -.2, -.3])
    return np.stack([np.eye(4), rig, child, np.eye(4), hidden, tip, track, eye])


def check(frame, qpos, order):
    assert frame.objects == tuple(OBJECTS[index] for index in order)
    expected = np.stack([reference(row) for row in qpos])[:, order]
    assert frame.xpos.dtype == frame.xmat.dtype == qpos.dtype
    actual = np.concatenate((frame.xmat, frame.xpos[..., None]), axis=-1)
    target = expected[..., :3, :]
    ratio = np.abs(actual - target) / ((1 + np.abs(target)) * 16 * np.finfo(qpos.dtype).eps)
    assert np.max(ratio) <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shuffle', [False, True])
def test_rigid_frames(dtype, nenv, shuffle):
    model, data = scene(dtype, nenv)
    order = ORDER if shuffle else list(range(8))
    keys = [OBJECTS[index][1:3] for index in order] if shuffle else None
    publisher = RenderPosePublisher(model, data, keys)
    history = []
    for step in range(3):
        data = refresh(model, data, step)
        before = {field.name: value.copy() for field in fields(data)
                  if isinstance(value := getattr(data, field.name), np.ndarray)}
        version = np.arange(nenv) + step
        frame = publisher.publish(data, version, np.zeros(nenv, dtype=int))
        np.testing.assert_array_equal(frame.updated, np.ones(nenv, bool))
        for name in ('xpos', 'xmat'):
            sources = [before[prefix + name] for prefix in ('', 'geom_', 'cam_')]
            np.testing.assert_array_equal(getattr(frame, name), np.concatenate(sources, axis=1)[:, order])
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(data, name), value)
        history.append((frame, before['qpos'], before['time'], version.copy()))
        version[:] = -1
        for name in FIELDS:
            getattr(data, name).fill(np.nan)
    for frame, qpos, time, version in history:
        np.testing.assert_array_equal(frame.time, time)
        np.testing.assert_array_equal(frame.frame, version)
        np.testing.assert_array_equal(frame.generation, np.zeros(nenv, dtype=int))
        check(frame, qpos, order)


@pytest.mark.parametrize('late', FIELDS)
def test_mixed_versions(late):
    model, data = scene(np.float32, 3)
    publisher = RenderPosePublisher(model, data)
    generation = np.zeros(3, dtype=int)
    old = refresh(model, data, 0)
    prior = old.qpos.copy()
    publisher.publish(old, np.array([1, 1, 1]), generation)
    current = refresh(model, data, 1)
    versions = dict.fromkeys(FIELDS, np.array([2, 3, 0]))
    versions[late] = np.array([1, 3, 0])
    partial = publisher.publish(current, versions, generation)
    np.testing.assert_array_equal(partial.updated, [False, True, False])
    np.testing.assert_array_equal(partial.frame, [1, 3, 1])
    np.testing.assert_array_equal(partial.time, [0, 1 + 1 / 256, 2 / 256])
    prior[1] = current.qpos[1]
    check(partial, prior, range(8))
    prior[0] = current.qpos[0]
    completed = publisher.publish(current, np.array([2, 3, 1]), generation)
    np.testing.assert_array_equal(completed.updated, [True, False, False])
    np.testing.assert_array_equal(completed.frame, [2, 3, 1])
    check(completed, prior, range(8))


def test_generation_and_subset():
    model, data = scene(np.float64, 2)
    publisher = RenderPosePublisher(model, data, [('cam', 1), ('geom', 1)])
    data = refresh(model, data, 1)
    old = data.qpos.copy()
    publisher.publish(data, [8, 8], [0, 0])
    data = refresh(model, data, 2)
    generation = dict.fromkeys(FIELDS, [1, 0])
    generation['cam_xmat'] = [0, 0]
    empty = publisher.publish(data, [0, 8], generation, reset_ids=[0])
    np.testing.assert_array_equal(empty.frame, [-1, 8])
    np.testing.assert_array_equal(empty.generation, [1, 0])
    assert not empty.updated.any() and not empty.xpos[0].any() and not empty.xmat[0].any()
    new = publisher.publish(data, [0, 9], [1, 1])
    np.testing.assert_array_equal(new.frame, [0, 8])
    old[0] = data.qpos[0]
    check(new, old, [7, 4])


@pytest.mark.parametrize('keys', [[('cam', 2)], [('body', -1)], [('geom', True)], [('site', 0)],
                                  [('geom', 0), ('geom', 0)]])
def test_invalid_keys(keys):
    model, _ = scene(np.float32, 1)
    with pytest.raises(ValueError):
        scene_objects(model, keys)


def test_invalid_input_does_not_reset():
    model, data = scene(np.float32, 1)
    data = refresh(model, data, 0)
    publisher = RenderPosePublisher(model, data)
    publisher.publish(data, [4], [0])
    with pytest.raises(ValueError, match='cam_xmat'):
        publisher.publish(data.replace(cam_xmat=data.cam_xmat[:, :1]), [0], [1], reset_ids=[0])
    with pytest.raises(ValueError, match='signed integer'):
        publisher.publish(data, [0.5], [1], reset_ids=[0])
    retained = publisher.publish(data, [3], [0])
    np.testing.assert_array_equal(retained.frame, [4])
    np.testing.assert_array_equal(retained.generation, [0])
    check(retained, data.qpos, range(8))


@pytest.mark.parametrize('nenv', [0, 1])
def test_world_only(nenv):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = kinematics.run(model, loader.make_data(model, nenv))
    zeros = np.zeros(nenv, int)
    frame = RenderPosePublisher(model, data).publish(data, zeros, zeros)
    assert frame.objects == OBJECTS[:1]
    np.testing.assert_array_equal(frame.xmat, np.broadcast_to(np.eye(3), (nenv, 1, 3, 3)))
    np.testing.assert_array_equal(frame.xpos, np.zeros((nenv, 1, 3)))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_pose_export import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    model, _ = scene(np.float32, 1)
    programs = {}
    assert device.BINDING is numpy_ref.BINDING is shared.BINDING
    assert device.STAGES is numpy_ref.STAGES is shared.STAGES

    def run(data, state, frame, generation, reset_ids=(), *, group=1, pad=False):
        entry = shared.make_exchange(model, data, state, frame, generation, reset_ids=reset_ids)
        before = tuple(value.copy() for value in entry.inputs())
        expected = numpy_ref.run(model, entry)
        keys = [(obj.kind, obj.model_id) for obj in state.objects]
        kernel = device.build(model, group, keys=keys)
        assert kernel is device.build(model, group, keys=keys)
        if state.objects == shared.scene_objects(model) and group == 1:
            assert kernel is device.build(model)
        assert isinstance(kernel, _conv.Kernel) and kernel.reads == shared.BINDING.reads
        assert kernel.writes == shared.BINDING.writes and kernel.G == group
        remaining = data.nenv

        def launch(*args):
            nonlocal remaining
            size = 128 * group
            valid = min(remaining, size)
            if pad and remaining < size:
                for value in args:
                    value.reshape(size, -1)[remaining:] = 17
            remaining -= size
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            elif kernel.function not in programs:
                folder = tmp_path_factory.mktemp('render_pose')
                outputs, programs[kernel.function] = _compile(kernel, args, folder)
            else:
                outputs = programs[kernel.function](args)
            assert len(outputs) == len(kernel.writes)
            for name in ('front', 'updated'):
                value = outputs[kernel.writes.index(name)]
                assert value.dtype == np.int32
                assert np.isin(value.reshape(size)[:valid], [0, 1]).all()
            return outputs

        if request.param == 'nki' and data.nenv:
            with simulator_only():
                actual = kernel.run(entry, launch) if pad else kernel.simulate(entry)
        else:
            actual = kernel.run(entry, launch)
        assert actual.objects == state.objects
        for value, saved in zip(entry.inputs(), before, strict=True):
            np.testing.assert_array_equal(value, saved, strict=True)
        for name, value, target in zip(kernel.writes, actual.outputs(), expected.outputs(), strict=True):
            np.testing.assert_array_equal(value, target, strict=True, err_msg=name)
            assert not any(np.shares_memory(value, source) for source in entry.inputs())
        for field in ('time', 'xpos', 'xmat'):
            assert not np.shares_memory(getattr(actual, 'render_' + field), getattr(actual, 'buffer_' + field))
        return actual

    return model, run


def _scene(model, count, order=None):
    data = loader.make_data(model, count, dtype=np.float32)
    keys = None if order is None else [OBJECTS[index][1:3] for index in order]
    return data, shared.initial_state(model, data, keys)


@pytest.mark.simulator
@pytest.mark.parametrize('count,order', [(1, None), (7, ORDER), (129, ORDER), (129, [7, 2, 6])])
def test_consecutive_world_poses(execute, count, order):
    from tests.render.export.test_render_pose_binding import check_pose, poses

    model, run = execute
    data, state = _scene(model, count, order)
    history = []
    for step in range(3):
        data = poses(model, data, step)
        version = np.arange(count, dtype=np.int64) + 2**55 + step
        state = run(data, state, version, np.zeros(count, int), pad=step == 2)
        assert state.updated.all()
        np.testing.assert_array_equal(state.frame, version)
        np.testing.assert_array_equal(state.front, 1 - step % 2)
        history.append((state, data.qpos.copy()))
    for result, qpos in history:
        check_pose(result, qpos, range(8) if order is None else order)


@pytest.mark.simulator
@pytest.mark.parametrize('late', FIELDS)
def test_split_frame(execute, late):
    from tests.render.export.test_render_pose_binding import poses

    model, run = execute
    data, state = _scene(model, 7)
    zero = np.zeros(7, int)
    first = run(poses(model, data, 0), state, zero + 4, zero)
    data = poses(model, data, 1)
    tags = dict.fromkeys(FIELDS, zero + 5)
    tags[late] = np.array([4, 3, 6, 5, -1, 5, 5])
    generations = dict.fromkeys(FIELDS, zero)
    generations[late] = np.array([0, 0, 0, 1, 0, 0, 0])
    partial = run(data, first, tags, generations)
    np.testing.assert_array_equal(partial.updated, [False] * 5 + [True, True])
    saved = getattr(data, late).copy()
    qpos = data.qpos.copy()
    changed = poses(model, data, 2).replace(**{late: saved})
    result = run(changed, partial, zero + 5, zero)
    np.testing.assert_array_equal(result.updated, [True, True, False, True, True, False, False])
    np.testing.assert_array_equal(result.render_xmat[2], first.render_xmat[2])
    np.testing.assert_array_equal(result.render_time[0], 1)
    np.testing.assert_array_equal(result.render_xpos[0, 1], qpos[0, :3])


@pytest.mark.simulator
def test_reset_and_carry(execute):
    from neuron_sim.render.export.render_pose_export import kernel as device
    from tests.render.export.test_render_pose_binding import poses

    model, run = execute
    data, state = _scene(model, 129)
    state.generation[:4] = [2**16 - 1, 2**32 - 1, 2**48 - 1, 2**63 - 2]
    old = run(poses(model, data, 0), state, np.full(129, 2**63 - 1), state.generation)
    generation = old.generation.copy()
    generation[[0, 1, 2, 3, 128]] += 1
    new = run(poses(model, data, 1), old, np.zeros(129, int), generation, [0, 1, 2, 3, 4, 128])
    np.testing.assert_array_equal(np.flatnonzero(new.updated), [0, 1, 2, 3, 128])
    assert new.frame[4] == -1 and new.front[4] == 0
    np.testing.assert_array_equal(new.buffer_xmat[4], 0)
    exhausted = shared.make_exchange(model, data, new, np.zeros(129, int), generation, reset_ids=[3])
    with pytest.raises(OverflowError, match='generation'):
        next(device.build(model).batches(exhausted))


@pytest.mark.simulator
def test_signed_versions_and_padding(execute):
    from tests.render.export.test_render_pose_binding import poses

    model, run = execute
    data, state = _scene(model, 129)
    data = poses(model, data, 2)
    tags = np.resize(np.array([-(2**63), -2, -1, 0, 65535, 2**32 - 1, 2**48 - 1, 2**63 - 2]), 129)
    generation = np.zeros(129, int)
    first = run(data, state, tags, generation, group=2)
    np.testing.assert_array_equal(first.updated, tags >= 0)
    second = run(data, first, tags + 1, generation, group=2, pad=True)
    np.testing.assert_array_equal(second.updated, tags >= -1)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 129, 0])
def test_time_only(execute, count):
    model, run = execute
    data, state = _scene(model, count, [])
    data.time[:] = np.arange(count) + .25
    tags = {'time': np.zeros(count, int)}
    result = run(data, state, tags, tags)
    assert result.updated.all() and result.objects == ()
    assert result.render_xmat.shape == (count, 0, 3, 3)
    np.testing.assert_array_equal(result.render_time, data.time)


@pytest.mark.simulator
def test_rejected_nonfinite_source(execute):
    from tests.render.export.test_render_pose_binding import poses

    model, run = execute
    data, state = _scene(model, 7)
    data = poses(model, data, 1)
    zero = np.zeros(7, int)
    old = run(data, state, zero, zero)
    data.cam_xmat[1] = np.nan
    data.geom_xpos[2] = np.inf
    generation = np.array([0, 1, 1, 0, 0, 0, 0])
    new = run(data, old, zero + 1, generation)
    assert np.isfinite(new.render_xmat).all() and np.isfinite(new.pending_xpos).all()
    np.testing.assert_array_equal(np.flatnonzero(~new.updated), [1, 2])
