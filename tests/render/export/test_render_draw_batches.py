"""Ordered enumeration and draw replay for external render batches.

Exact comparisons of both simulator paths with the external draw reference.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.export.render_draw_batches import reference as render_draw_batches
from neuron_sim.render.export.render_draw_batches import reference as numpy_ref
from neuron_sim.render.export.render_visibility.reference import RenderVisibility, render_visibility
from tests.support.compiled import namespace
from tests.support.chip_probe import resources

REFERENCE_KEYS = np.array([
    [2, 4, 1], [0, 4, 1], [2, 4, 0], [1, 9, 0], [2, 4, 1],
    [0, -1, 1], [2, 8, 0], [0, 4, 1], [2, 4, 1], [3, 4, 0],
])
REFERENCE_RANGES = np.array([[51, 12, -3], [63, 0, 99], [0, 51, 17], [90, 3, 0]])


def _visibility(mask):
    ids = np.full(mask.shape, -1, np.int32)
    for env, camera in np.ndindex(mask.shape[:2]):
        rows = np.flatnonzero(mask[env, camera])
        ids[env, camera, :len(rows)] = 10000 * env + 7 * (mask.shape[-1] - 1 - rows)
    return RenderVisibility(None, mask, ids, None, mask.sum(axis=-1))


def reference_check(visibility, keys=REFERENCE_KEYS, ranges=REFERENCE_RANGES):
    result = render_draw_batches.run(visibility, *keys.T, ranges)
    rows = list(map(tuple, keys))
    groups = sorted(set(rows))
    views = visibility.visible.shape[:2]
    expected = {'group_key': np.array(groups, np.int32).reshape(-1, 3)}
    for field in ('source_index', 'source_slot', 'instance_id', 'inverse'):
        expected[field] = np.full(visibility.visible.shape, -1, np.int32)
    expected['group_offset'] = np.zeros((*views, len(groups) + 1), np.int32)
    expected['group_count'] = np.zeros((*views, len(groups)), np.int32)
    expected['draw_group'] = np.full((*views, len(groups)), -1, np.int32)
    expected['draw_args'] = np.zeros((*views, len(groups), 5), np.int32)
    expected['draw_count'] = np.zeros(views, np.int32)
    for view in np.ndindex(views):
        visible = [index for index, flag in enumerate(visibility.visible[view]) if flag]
        cursor = 0
        draws = 0
        for group, key in enumerate(groups):
            first, length, base = ranges[key[0]]
            start = cursor
            for packed, index in enumerate(visible):
                if rows[index] != key or not length:
                    continue
                expected['instance_id'][view][cursor] = visibility.instance_id[view][packed]
                expected['source_index'][view][cursor] = index
                expected['source_slot'][view][cursor] = packed
                expected['inverse'][view][index] = cursor
                cursor += 1
            expected['group_offset'][view][group + 1] = cursor
            expected['group_count'][view][group] = cursor - start
            if cursor > start:
                expected['draw_group'][view][draws] = group
                expected['draw_args'][view][draws] = length, cursor - start, first, base, start
                draws += 1
        expected['draw_count'][view] = draws

    assert set(result._fields) == set(expected)
    for name, table in expected.items():
        actual = getattr(result, name)
        np.testing.assert_array_equal(actual, table, strict=True, err_msg=name)
        assert actual.flags.c_contiguous, name

    for view in np.ndindex(views):
        hits = [0] * len(rows)
        for draw in range(result.draw_count[view]):
            key = tuple(result.group_key[result.draw_group[view][draw]])
            _, size, _, _, start = result.draw_args[view][draw]
            for slot in range(start, start + size):
                index = result.source_index[view][slot]
                assert rows[index] == key
                assert result.inverse[view][index] == slot
                packed = result.source_slot[view][slot]
                assert result.instance_id[view][slot] == visibility.instance_id[view][packed]
                hits[index] += 1
        assert hits == [int(flag and ranges[key[0], 1] > 0)
                        for flag, key in zip(visibility.visible[view], rows, strict=True)]
    return result


@pytest.mark.parametrize('indices', [[], [3], [9], [0, 4, 8], [0, 2, 6], [1, 5, 7], [1, 2, 3, 8, 9], range(10)])
def test_group_boundaries(indices):
    mask = np.zeros((1, 1, len(REFERENCE_KEYS)), bool)
    mask[..., indices] = True
    reference_check(_visibility(mask))


@pytest.mark.parametrize('nenv,ncamera,ninstance', [
    (0, 2, 3), (2, 0, 7), (1, 3, 0), (1, 1, 1), (7, 4, 37), (129, 3, 23), (2, 2, 257),
])
def test_batched_views(nenv, ncamera, ninstance):
    rng = np.random.default_rng(803)
    keys = rng.integers([0, -1, 0], [4, 5, 3], (ninstance, 3))
    mask = rng.random((nenv, ncamera, ninstance)) < 0.6
    reference_check(_visibility(mask[::-1, :, ::-1]), keys)


@pytest.mark.parametrize('same_key', [True, False])
def test_full_capacity(same_key):
    keys = np.zeros((129, 3), np.int32)
    if not same_key:
        keys[:, 1] = np.arange(129)[::-1]
    visibility = _visibility(np.ones((2, 1, len(keys)), bool))
    visibility.instance_id.fill(42)
    reference_check(visibility, keys)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hide_and_restore(dtype):
    shape = (7, len(REFERENCE_KEYS))
    world = np.broadcast_to(np.eye(4, dtype=dtype), (*shape, 4, 4)).copy()
    world[..., 0, 3] = np.arange(len(REFERENCE_KEYS)) / 16
    clip = np.broadcast_to(np.eye(4, dtype=dtype), (7, 3, 4, 4))
    ids = np.arange(len(REFERENCE_KEYS), dtype=np.int32) * 31 + 101
    layers = 1 + np.arange(len(REFERENCE_KEYS)) % 2
    enabled = np.ones(shape, bool)
    for frame in range(4):
        if frame == 1:
            enabled[::2, [0, 2, 4, 8]] = False
        elif frame == 2:
            enabled.fill(False)
        elif frame == 3:
            enabled.fill(True)
        visibility = render_visibility(world, np.zeros(6), clip, ids, layers, [1, 2, 3], enabled)
        result = reference_check(visibility)
        env, camera, slot = np.nonzero(result.source_index >= 0)
        source = result.source_index[env, camera, slot]
        packed = result.source_slot[env, camera, slot]
        np.testing.assert_array_equal(visibility.transform[env, camera, packed], world[env, source])
        np.testing.assert_array_equal(result.instance_id[env, camera, slot], ids[source])
        if frame == 0:
            initial = result
        elif frame == 3:
            for actual, original in zip(result, initial, strict=True):
                np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize('mesh', [-1, len(REFERENCE_RANGES)])
def test_invalid_mesh(mesh):
    visibility = _visibility(np.ones((1, 1, 1), bool))
    with pytest.raises(ValueError, match='mesh_id'):
        render_draw_batches.run(visibility, [mesh], [0], [1], REFERENCE_RANGES)


def test_inconsistent_packed_count():
    visibility = _visibility(np.ones((1, 2, len(REFERENCE_KEYS)), bool))
    visibility.count[0, 1] -= 1
    with pytest.raises(ValueError, match='count'):
        render_draw_batches.run(visibility, *REFERENCE_KEYS.T, REFERENCE_RANGES)


def test_empty_scene():
    reference_check(_visibility(np.zeros((2, 3, 0), bool)), REFERENCE_KEYS[:0], REFERENCE_RANGES[:0])


def test_only_prefix_contains_ids():
    visibility = _visibility(np.array([[[False, True, False]]]))
    visibility.instance_id[..., 1:] = 77
    reference_check(visibility, REFERENCE_KEYS[:3])
    visibility.instance_id[..., 0] = -1
    with pytest.raises(ValueError, match='instance IDs'):
        render_draw_batches.run(visibility, *REFERENCE_KEYS[:3].T, REFERENCE_RANGES)


KERNEL_RANGES = np.array([[17, 9, -11], [30, 0, 3], [16777217, 2147483647, -2147483647]], np.int32)
KERNEL_KEYS = np.array([[2, 9, 0], [0, 1, 1], [1, 3, 0], [2, 9, 0], [0, 1, -1], [0, -4, 1],
                        [2, 9, 1], [0, 1, 1], [2, 9, 0], [0, 1, -1]], np.int32)


def _frame(mask):
    count = mask.sum(axis=-1, dtype=np.int32)
    ids = np.full(mask.shape, -1, np.int32)
    for env, camera in np.ndindex(count.shape):
        rows = np.flatnonzero(mask[env, camera])
        ids[env, camera, :len(rows)] = 2147483647 - 7919 * env - 173 * camera - rows * 3
    return RenderVisibility(None, mask, ids, None, count)


def _cases(case):
    rng = np.random.default_rng(161)
    keys = KERNEL_KEYS.copy()
    if case == 'restore':
        world = np.broadcast_to(np.eye(4, dtype=np.float32), (7, len(keys), 4, 4))
        clip = np.broadcast_to(np.eye(4, dtype=np.float32), (7, 2, 4, 4))
        layers = 1 + np.arange(len(keys)) % 2
        enabled = np.ones(world.shape[:2], bool)
        frames = []
        for frame in range(4):
            if frame == 1:
                enabled[::2, [0, 2, 4, 8]] = False
            elif frame == 2:
                enabled.fill(False)
            elif frame == 3:
                enabled.fill(True)
            frames.append(render_visibility(world, np.zeros(6, np.float32), clip, np.arange(len(keys)) + 100,
                                            layers, np.array([3, 2]), enabled))
        return keys, frames
    if case == 'empty':
        mask = np.zeros((1, 1, len(keys)), bool)
    elif case == 'zero_mesh':
        mask = (keys[:, 0] == 1)[None, None, :]
    elif case == 'full':
        mask = np.ones((1, 1, len(keys)), bool)
    elif case == 'cross_batch':
        mask = rng.random((129, 3, len(keys))) < .6
        mask[[0, 127, 128], 0, :] = True
        mask[128, 0, [1, 4]] = False
    elif case == 'wide':
        keys = np.resize(keys, (129, 3))
        mask = rng.random((3, 1, len(keys))) < .7
        mask[0] = True
    elif case == 'one_group':
        keys[:] = (2, 8, -9)
        mask = np.ones((7, 2, len(keys)), bool)
        mask[1::2, 1, ::2] = False
    elif case == 'extremes':
        keys[:, 0] = 2
        keys[:, 1] = [16777217, 16777216, -2147483648, 2147483647, 0, -1, 1, 4, 2, 3]
        mask = rng.random((5, 1, len(keys))) < .7
        mask[0] = True
    elif case == 'singleton':
        keys = keys[:1]
        mask = np.array([[[True]], [[False]]])
    elif case == 'no_instances':
        keys = keys[:0]
        mask = np.empty((2, 1, 0), bool)
    elif case == 'random':
        keys = rng.integers([0, -2, -2], [3, 3, 3], (37, 3), dtype=np.int32)
        mask = rng.random((13, 2, len(keys))) < .6
    else:
        raise AssertionError(case)
    frame = _frame(mask)
    if case == 'one_group':
        frame.instance_id.fill(16777217)
    return keys, [frame]


def kernel_check(actual, frame, keys):
    expected = numpy_ref.run(frame, *keys.T, KERNEL_RANGES)
    assert actual._fields == expected._fields
    for name in expected._fields:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for view in np.ndindex(frame.count.shape):
        end = actual.group_offset[view][-1]
        source = actual.source_index[view][:end]
        slots = actual.source_slot[view][:end]
        np.testing.assert_array_equal(actual.inverse[view][source], np.arange(end))
        np.testing.assert_array_equal(frame.instance_id[view][slots], actual.instance_id[view][:end])
        assert np.all(actual.draw_group[view][actual.draw_count[view]:] == -1)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('case', ['empty', 'full', 'zero_mesh', 'cross_batch', 'wide', 'one_group',
                                  'extremes', 'restore', 'singleton', 'no_instances', 'random'])
def test_batches(case, backend, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_draw_batches import kernel as draws

    keys, frames = _cases(case)
    spec, initial = draws.bind(frames[0], *keys.T, KERNEL_RANGES)
    group = 2 if case == 'one_group' else 1
    kernel = draws.build(spec, G=group)
    assert kernel is draws.build(spec, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.reads == ('visible', 'instance_id')

    def compiled(*inputs):
        folder = tmp_path_factory.mktemp('draws')
        compile_trn2 = namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        return outputs

    for frame in frames:
        if backend == 'trn2':
            actual = kernel.execute(frame, compiled)
        elif group == 1:
            data = initial.replace(visible=frame.visible, instance_id=frame.instance_id, count=frame.count)
            actual, info = _conv.run_segment(spec, data, draws.BINDING.segment)
            assert info['executed'] == 'simulator'
            assert info['instructions']['DMA'] == 13 * ((data.nenv + 127) // 128)
        else:
            actual = kernel.simulate(frame)
        kernel_check(actual, frame, keys)
