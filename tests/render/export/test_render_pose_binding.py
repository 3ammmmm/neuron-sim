"""Exercise positional exchange without a persistent publisher."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.render.export.render_pose_export import static as shared
from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.render.export.render_pose_export import reference as numpy_ref
from neuron_sim.types import Binding
from tests.render.export.test_render_pose_export import FIELDS, OBJECTS, ORDER, reference, scene

CARRY = ('generation', 'frame', 'front', 'buffer_time', 'buffer_xpos', 'buffer_xmat',
         'pending_frame', 'pending_time', 'pending_xpos', 'pending_xmat')
VISIBLE = ('updated', 'render_time', 'render_xpos', 'render_xmat')


def test_contract():
    assert numpy_ref.STAGES is shared.STAGES and shared.STAGES == ('mj_fwdPosition',)
    assert numpy_ref.BINDING is shared.BINDING
    assert shared.BINDING == Binding('render_pose_export', FIELDS + ('source_frame', 'source_generation', 'reset')
                                     + CARRY, CARRY + VISIBLE)


def exchange(model, data, old, frame, generation, reset_ids=()):
    sources = [getattr(data, name) for name in FIELDS] + [getattr(old, name) for name in CARRY]
    saved_sources = [value.copy() for value in sources]
    entry = shared.make_exchange(model, data, old, frame, generation, reset_ids=reset_ids)
    ports = entry.inputs()
    assert entry.source_frame.dtype == entry.source_generation.dtype == np.int64
    assert entry.source_frame.shape == entry.source_generation.shape == (data.nenv, len(FIELDS))
    assert entry.reset.dtype == bool and entry.reset.shape == (data.nenv,)
    for name, value in zip(shared.BINDING.reads, ports, strict=True):
        assert value is getattr(entry, name)
    packed = shared.RenderPoseExchange(old.objects, **dict(zip(shared.BINDING.reads, ports, strict=True)))
    result = numpy_ref.run(model, packed)
    outputs = result.outputs()
    for name, value in zip(shared.BINDING.writes, outputs, strict=True):
        assert value is getattr(result, name)
        assert not any(np.shares_memory(value, source) for source in ports)
    for value, saved in zip(sources, saved_sources, strict=True):
        np.testing.assert_array_equal(value, saved, strict=True)
    return entry.commit(outputs)


def poses(model, data, step):
    rng = np.random.default_rng(917)
    count = data.nenv
    translation = np.linspace(-2, 2, count) + step / 4
    data.qpos[:, :3] = translation[:, None] * [1, -.5, .25]
    quat = rng.standard_normal((count, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    if step:
        half = np.linspace(-np.pi, np.pi, count) / 2 + step / 8
        quat[:, 0] = np.cos(half)
        quat[:, 1:] = np.sin(half[:, None]) * np.array([2, -2, 1]) / 3
    data.qpos[:, 3:] = quat
    data.time[:] = np.arange(count) / 256 + step
    return camlight.run(model, kinematics.run(model, data))


def check_pose(result, qpos, order):
    assert result.objects == tuple(OBJECTS[index] for index in order)
    expected = np.stack([reference(row) for row in qpos])[:, order, :3]
    actual = np.concatenate((result.render_xmat, result.render_xpos[..., None]), axis=-1)
    assert actual.dtype == qpos.dtype
    ratio = abs(actual - expected) / (16 * np.finfo(qpos.dtype).eps * (1 + abs(expected)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [ORDER, [6, 2, 7, 4], [2, 1, 0]])
def test_tail_and_swaps(dtype, order):
    model, data = scene(dtype, 129)
    state = shared.initial_state(model, data, [OBJECTS[index][1:3] for index in order])
    generation = np.zeros(129, np.int64)
    for step in range(3):
        data = poses(model, data, step)
        version = np.arange(129, dtype=np.int64) + step
        new = exchange(model, data, state, version, generation)
        np.testing.assert_array_equal(new.generation, generation, strict=True)
        np.testing.assert_array_equal(new.frame, version, strict=True)
        np.testing.assert_array_equal(new.updated, np.ones(129, bool), strict=True)
        np.testing.assert_array_equal(new.front, 1 - step % 2)
        np.testing.assert_array_equal(new.render_time, data.time, strict=True)
        check_pose(new, data.qpos, order)
        for field in ('time', 'xpos', 'xmat'):
            source = (data.time if field == 'time' else np.concatenate(
                [getattr(data, prefix + field) for prefix in ('', 'geom_', 'cam_')], axis=1)[:, order])
            slots = getattr(new, 'buffer_' + field)
            visible = getattr(new, 'render_' + field)
            assert not np.shares_memory(visible, slots)
            np.testing.assert_array_equal(visible, source, strict=True)
            np.testing.assert_array_equal(slots[:, 1 - step % 2], source, strict=True)
            np.testing.assert_array_equal(slots[:, step % 2], getattr(state, 'buffer_' + field)[:, step % 2])
        state = new


@pytest.mark.parametrize('late', FIELDS)
def test_pending_survives_exchange(late):
    model, data = scene(np.float32, 3)
    state = shared.initial_state(model, data)
    zero = np.zeros(3, int)
    data = poses(model, data, 0)
    first = exchange(model, data, state, [4, 5, 6], zero)
    expected = data.qpos.copy()
    data = poses(model, data, 1)
    expected[0] = data.qpos[0]
    versions = dict.fromkeys(FIELDS, [5, 4, 7])
    versions[late] = [4, 4, 7]
    partial = exchange(model, data, first, versions, zero)
    np.testing.assert_array_equal(partial.frame, [4, 5, 7])
    np.testing.assert_array_equal(partial.updated, [False, False, True])
    np.testing.assert_array_equal(partial.front, [1, 1, 0])
    expected[2] = data.qpos[2]
    saved = getattr(data, late).copy()
    data = poses(model, data, 2).replace(**{late: saved})
    complete = exchange(model, data, partial, [5, 5, 7], zero)
    np.testing.assert_array_equal(complete.updated, [True, False, False])
    np.testing.assert_array_equal(complete.frame, [5, 5, 7])
    np.testing.assert_array_equal(complete.render_time, [1, 1 / 256, 1 + 2 / 256])
    check_pose(complete, expected, range(8))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reset_is_local_and_precedes_ingest(dtype):
    model, data = scene(dtype, 129)
    state = shared.initial_state(model, data)
    zero = np.zeros(129, int)
    data = poses(model, data, 0)
    old = exchange(model, data, state, zero + 8, zero)
    expected = data.qpos.copy()
    data = poses(model, data, 1)
    generation = zero.copy()
    generation[128] = 1
    new = exchange(model, data, old, zero, generation, [1, 128, 1])
    np.testing.assert_array_equal(new.updated, np.arange(129) == 128)
    np.testing.assert_array_equal(new.generation, np.isin(np.arange(129), [1, 128]).astype(int))
    np.testing.assert_array_equal(new.frame[[1, 128]], [-1, 0])
    neighbors = ~np.isin(np.arange(129), [1, 128])
    for name in CARRY + VISIBLE[1:]:
        value = getattr(new, name)
        np.testing.assert_array_equal(value[neighbors], getattr(old, name)[neighbors], strict=True)
        if name != 'generation':
            np.testing.assert_array_equal(value[1], -1 if name in ('frame', 'pending_frame') else 0)
    expected[128] = data.qpos[128]
    generation[1] = 1
    data = poses(model, data, 2)
    expected[1] = data.qpos[1]
    restored = exchange(model, data, new, zero, generation)
    np.testing.assert_array_equal(restored.updated, np.arange(129) == 1)
    check_pose(restored, expected, range(8))


@pytest.mark.parametrize('count', [0, 1, 129])
def test_empty_selection(count):
    model, data = scene(np.float32, count)
    state = shared.initial_state(model, data, [])
    tags = {'time': np.zeros(count, int)}
    data.time[:] = np.arange(count)
    result = exchange(model, data, state, tags, tags)
    assert result.objects == () and result.updated.all()
    assert result.render_xpos.shape == (count, 0, 3)
    assert result.render_xmat.shape == (count, 0, 3, 3)
    np.testing.assert_array_equal(result.render_time, data.time, strict=True)


def test_exhausted_generation():
    model, data = scene(np.float64, 1)
    old = replace(shared.initial_state(model, data), generation=np.array([np.iinfo(np.int64).max]))
    with pytest.raises(OverflowError, match='generation'):
        numpy_ref.run(model, shared.make_exchange(model, data, old, [0], [0], reset_ids=[0]))
