"""Independent object, environment and publication labels for host routing.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.render.export import pose_publish_shard_layout as routes
from neuron_sim.render.export import step_pose_export as poses
from neuron_sim.sim import Sim
from neuron_sim.render.export.render_pose_export.static import SceneObject
from neuron_sim.render.export.render_pose_export.reference import RenderPoseFrame

XML = """<mujoco><option timestep="0.125" gravity="0 0 0"/>
<worldbody><body name="base"><joint type="slide" axis="1 0 0"/>
<geom name="hidden" type="sphere" size=".25" pos="2 0 0" rgba="1 1 1 0"/>
<camera name="eye" pos="4 0 0"/></body></worldbody></mujoco>"""
OBJECTS = (SceneObject(3, 'cam', 0, 'eye', 1, True), SceneObject(0, 'body', 0, 'world', 0, True),
           SceneObject(2, 'geom', 0, 'hidden', 1, False), SceneObject(1, 'body', 1, 'base', 1, True))


def _sim(count, objects=OBJECTS, dtype=np.float32):
    sim = Sim(mujoco.MjModel.from_xml_string(XML), nenv=count, dtype=dtype)
    poses.enable(sim, [(obj.kind, obj.model_id) for obj in objects])
    return sim


def _layout(groups, objects=OBJECTS, dtype=np.float32):
    sim = _sim(sum(map(len, groups)), objects, dtype)
    return routes.build(sim._model, sim._data, groups)


def _parts(groups, objects, generation, frame, updated, time):
    parts = []
    for core, group in enumerate(groups):
        order = objects[core:] + objects[:core]
        ids = np.asarray(group, dtype=int)
        labels = np.array([obj.index for obj in order], dtype=int)
        code = (generation[ids] * 1000000 + frame[ids] * 100000 + ids * 100)[:, None] + labels * 10
        pos = (code[..., None] + np.arange(3)).astype(time.dtype)
        mat = -(code[..., None, None] + np.arange(9).reshape(3, 3)).astype(time.dtype)
        parts.append((group, RenderPoseFrame(order, generation[ids], frame[ids], updated[ids], time[ids], pos, mat)))
    return parts


def _check(snapshot, ids, objects, generation, frame, updated, time):
    assert snapshot.objects == objects
    assert snapshot.xpos.shape == (len(ids), len(objects), 3)
    assert snapshot.xmat.shape == (len(ids), len(objects), 3, 3)
    for actual, expected in zip(snapshot[1:5], (generation, frame, updated, time), strict=True):
        np.testing.assert_array_equal(actual, expected[ids], strict=True)
    for axis in (snapshot.xpos, snapshot.xmat):
        assert axis.dtype == time.dtype
    for target, env in enumerate(ids):
        for slot, obj in enumerate(objects):
            base = 1000000 * generation[env] + 100000 * frame[env] + 100 * env + 10 * obj.index
            np.testing.assert_array_equal(snapshot.xpos[target, slot], [base, base + 1, base + 2])
            np.testing.assert_array_equal(snapshot.xmat[target, slot].flat, range(-base, -base - 9, -1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,objects', [(0, OBJECTS), (1, ()), (7, OBJECTS[::-2]), (129, OBJECTS)])
def test_routes_and_retained_reads(count, objects, dtype):
    envs = np.arange(count)
    groups = [envs[::-3], envs[-2::-3], envs[-3::-3], []]
    publication = _layout(groups, objects, dtype)
    for core, group in enumerate(groups):
        for local, env in enumerate(group):
            row = publication.rows[env]
            assert (row.env, row.shard, row.local, row.phase) == (env, core, local, 'initial')
    time = np.zeros(count, dtype)
    generation = np.zeros(count, np.int64)
    frame = np.zeros(count, np.int64)
    updated = np.ones(count, bool)
    history = []
    for step in range(4):
        if step == 2:
            selected = envs[::4]
            time[selected] = 0
            generation[selected] += 1
            frame[selected] = 0
            updated[:] = np.isin(envs, selected)
            publication = publication.reset(selected, time)
        elif step:
            time += (envs + 1) * 0.125
            frame += 1
            updated[:] = True
            publication = publication.advance(time)
        for env, row in enumerate(publication.rows):
            assert row.phase == ('initial' if frame[env] == 0 else 'integrate')
        parts = _parts(groups, objects, generation, frame, updated, time)
        ids = np.concatenate((envs[::-1], envs[::3]))
        snapshot = publication.read(parts, ids)
        expected = tuple(value.copy() for value in (generation, frame, updated, time))
        history.append((snapshot, expected))
        repeated = publication.read(parts, ids)
        _check(repeated, ids, objects, *expected)
        for value in repeated[1:]:
            value.fill(0)
        for _, source in parts:
            for value in source[1:]:
                value.fill(0)
    for snapshot, expected in history:
        _check(snapshot, ids, objects, *expected)


@pytest.fixture
def endpoint():
    groups = [[2, 0], [1]]
    time = np.full(3, 0.125, np.float32)
    publication = _layout(groups).advance(time)
    parts = _parts(groups, OBJECTS, np.zeros(3, np.int64), np.ones(3, np.int64), np.ones(3, bool), time)
    return publication, parts


@pytest.mark.parametrize('field', ['generation', 'frame', 'time', 'updated'])
def test_reject_mixed_publications(endpoint, field):
    publication, parts = endpoint
    getattr(parts[0][1], field)[1] = (1 << 32) if field == 'generation' else 0
    with pytest.raises(ValueError, match='publication mismatch for environment 0'):
        publication.read(parts, [2, 0])


def test_full_shard_tail_owned_after_reuse():
    ids = np.arange(129)
    groups = [ids]
    time = ids.astype(np.float32) + 0.5
    publication = _layout(groups).advance(time)
    generation = np.zeros(129, np.int64)
    frame = np.ones(129, np.int64)
    updated = np.ones(129, bool)
    parts = _parts(groups, OBJECTS, generation, frame, updated, time)
    retained = publication.read(parts)
    for value in parts[0][1][1:]:
        value.fill(0)
    _check(retained, ids, OBJECTS, generation, frame, updated, time)


def test_same_time_and_frame_after_another_reset(endpoint):
    publication, parts = endpoint
    time = np.array([0, 0.125, 0.125], np.float32)
    publication = publication.reset([0], time)
    source = parts[0][1]
    source.updated[:] = [False, True]
    source.generation[1] = 1
    source.time[1] = source.frame[1] = 0
    first = publication.read(parts, [0, 0])
    publication = publication.reset([0], time)
    with pytest.raises(ValueError, match='publication mismatch'):
        publication.read(parts, [0])
    source.generation[1] = 2
    np.testing.assert_array_equal(publication.read(parts, [0]).generation, [2])
    np.testing.assert_array_equal(first.generation, [1, 1])


@pytest.mark.parametrize('error', ['duplicate', 'identity', 'inverse', 'shape', 'dtype'])
def test_reject_invalid_shard(endpoint, error):
    publication, parts = endpoint
    ids, source = parts[0]
    if error == 'duplicate':
        source = source._replace(objects=(OBJECTS[1], *OBJECTS[1:]))
    elif error == 'identity':
        source = source._replace(objects=(OBJECTS[0]._replace(body_id=0), *OBJECTS[1:]))
    elif error == 'inverse':
        ids = ids[::-1]
    elif error == 'shape':
        source = source._replace(xmat=source.xmat[:1])
    else:
        source = source._replace(frame=source.frame.astype(np.int32))
    parts[0] = ids, source
    with pytest.raises(ValueError):
        publication.read(parts)


def test_real_shard_endpoints_and_partial_reset():
    groups = [[3, 1], [0, 2]]
    publication = _layout(groups)
    sims = []
    for group, order in zip(groups, (OBJECTS[::-1], OBJECTS), strict=True):
        sim = Sim(mujoco.MjModel.from_xml_string(XML), nenv=2)
        sim.reset(qpos=np.array(group, np.float32)[:, None], qvel=np.ones((2, 1), np.float32))
        poses.enable(sim, [(obj.kind, obj.model_id) for obj in order])
        sims.append(sim)

    def read():
        return publication.read([(group, poses.read(sim)) for group, sim in zip(groups, sims, strict=True)])

    initial = read()
    for sim in sims:
        sim.forward()
        sim.step(0)
    np.testing.assert_array_equal(read().frame, [0] * 4)
    for sim in sims:
        sim.step()
    publication = publication.advance(np.full(4, 0.125, np.float32))
    endpoint = read()
    poses.reset(sims[0], [1], qpos=np.array([[10]], np.float32))
    publication = publication.reset([1], np.array([0.125, 0, 0.125, 0.125], np.float32))
    reset = read()
    np.testing.assert_array_equal(reset.updated, [False, True, False, False])
    np.testing.assert_array_equal(reset.generation, [0, 1, 0, 0])
    np.testing.assert_array_equal(reset.frame, [1, 0, 1, 1])
    for snapshot, positions in [(initial, np.arange(4)), (endpoint, np.arange(4) + 0.125),
                                (reset, np.array([0.125, 10, 2.125, 3.125]))]:
        np.testing.assert_array_equal(snapshot.xpos[..., 0],
                                      np.column_stack((positions + 4, np.zeros(4), positions + 2, positions)))
        np.testing.assert_array_equal(snapshot.xpos[..., 1:], 0)
        np.testing.assert_array_equal(snapshot.xmat, np.broadcast_to(np.eye(3), (4, 4, 3, 3)))
