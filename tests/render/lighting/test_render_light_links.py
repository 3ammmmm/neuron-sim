"""Run the same independent list checks on NKI and on the allocated trn2 program."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.lighting.render_light_links.reference import render_light_links
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _scene(nenv, ninstance=13, ncamera=3, nlight=5):
    rng = np.random.default_rng(6301)
    instances = (nenv, ninstance)
    lights = (nenv, nlight)
    return dict(
        instance_id=rng.integers(0, 100, instances, dtype=np.int32),
        instance_layer=rng.integers(0, 32, instances),
        camera_layer=rng.integers(0, 32, (nenv, ncamera)),
        light_layer=rng.integers(0, 32, lights),
        cast_shadow=rng.random(instances) < 0.6,
        receive_light=rng.random(instances) < 0.7,
        enabled=rng.random(instances) < 0.8,
        light_active=rng.random(lights) < 0.8,
        camera_visible=rng.random((nenv, ncamera, ninstance)) < 0.8,
    )


def _check(scene):
    result = render_light_links(**scene)
    ids = scene['instance_id']
    for records, layers, flag in (
        (result.visible, scene['camera_layer'], None),
        (result.receivers, scene['light_layer'], 'receive_light'),
        (result.casters, scene['light_layer'], 'cast_shadow'),
    ):
        shape = (*layers.shape, ids.shape[1])
        mask = np.zeros(shape, bool)
        identity = np.full(shape, -1, np.int32)
        offset = np.full(shape, -1, np.int32)
        count = np.zeros(layers.shape, np.int32)
        for env, group in np.ndindex(layers.shape):
            for source, instance_id in enumerate(ids[env]):
                if not scene['enabled'][env, source]:
                    continue
                if not int(scene['instance_layer'][env, source]) & int(layers[env, group]):
                    continue
                if flag is None:
                    if not scene['camera_visible'][env, group, source]:
                        continue
                elif not scene['light_active'][env, group] or not scene[flag][env, source]:
                    continue
                slot = count[env, group]
                mask[env, group, source] = True
                identity[env, group, slot] = instance_id
                offset[env, group, slot] = source
                count[env, group] += 1
        np.testing.assert_array_equal(records.mask, mask, strict=True)
        np.testing.assert_array_equal(records.instance_id, identity, strict=True)
        np.testing.assert_array_equal(records.source_offset, offset, strict=True)
        np.testing.assert_array_equal(records.count, count, strict=True)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('ninstance', [1, 13, 131])
def test_enumeration(nenv, ninstance):
    _check(_scene(nenv, ninstance))


@pytest.mark.parametrize('sizes', [(0, 4, 2, 3), (7, 0, 2, 3), (7, 5, 0, 3), (7, 5, 2, 0), (1, 0, 0, 0)])
def test_empty_axes(sizes):
    _check(_scene(*sizes))


def test_hidden_caster_and_receiver_only():
    result = render_light_links(
        [[90, 8, 90, 0, 42]], [4, 1, 3, 2, 0], [1, 2], [5, 2, 7],
        cast_shadow=[True, False, True, False, True], receive_light=[False, True, True, True, True],
        light_active=[True, True, False],
    )
    np.testing.assert_array_equal(result.visible.source_offset[0], [[1, 2, -1, -1, -1], [2, 3, -1, -1, -1]])
    np.testing.assert_array_equal(result.casters.instance_id[0, 0], [90, 90, -1, -1, -1])
    np.testing.assert_array_equal(result.casters.source_offset[0, 0], [0, 2, -1, -1, -1])
    np.testing.assert_array_equal(result.receivers.instance_id[0, 0], [8, 90, -1, -1, -1])
    np.testing.assert_array_equal(result.receivers.instance_id[0, 1], [90, 0, -1, -1, -1])
    np.testing.assert_array_equal(result.receivers.count, [[2, 2, 0]])
    np.testing.assert_array_equal(result.casters.count, [[2, 1, 0]])


def test_reference_frame_tail():
    scene = _scene(7)
    for name, field in scene.items():
        if name != 'instance_id':
            field.fill(1)
    full = _check(scene)
    scene['enabled'][:, ::2] = False
    scene['instance_id'] += 100
    scene['camera_layer'][:, 0] = 0
    scene['receive_light'][:, 1::4] = False
    scene['cast_shadow'][:, 3::4] = False
    sparse = _check(scene)
    scene['enabled'].fill(False)
    _check(scene)
    for before, after in zip(full, sparse, strict=True):
        assert np.all(before.count == 13)
        assert np.all(before.instance_id < 100)
        assert np.any(after.count > 0)
        assert np.all(after.instance_id[after.instance_id != -1] >= 100)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_frustum_only_filters_camera(dtype):
    transform = np.tile(np.eye(4, dtype=dtype), (2, 3, 1, 1))
    transform[:, :, 0, 3] = [0, 4, 9]
    clip = np.tile(np.eye(4, dtype=dtype), (2, 2, 1, 1))
    clip[:, 1, 0, 3] = -4
    ids = np.array([[42, 77, 3], [9, 6, 8]], np.int32)
    culled = render_visibility(transform, np.zeros(6, dtype), clip, ids, 1, [1, 1], True)
    links = render_light_links(ids, 1, [1, 1], [1], True, True, camera_visible=culled.visible)
    np.testing.assert_array_equal(links.visible.source_offset, [[[0, -1, -1], [1, -1, -1]]] * 2)
    np.testing.assert_array_equal(links.visible.instance_id, culled.instance_id)
    np.testing.assert_array_equal(links.casters.instance_id[:, 0], ids)
    np.testing.assert_array_equal(links.receivers.instance_id[:, 0], ids)


def test_high_bit_and_shared_layers():
    high = 1 << 63
    links = render_light_links([[2, 7], [4, 5]], [1, high], [high], [high | 1], True, True, enabled=[[1, 1], [1, 0]])
    np.testing.assert_array_equal(links.visible.instance_id, [[[7, -1]], [[-1, -1]]])
    np.testing.assert_array_equal(links.receivers.instance_id, [[[2, 7]], [[4, -1]]])
    np.testing.assert_array_equal(links.casters.source_offset, [[[0, 1]], [[0, -1]]])


def compiled(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{num}-birsim.npy' for num in range(len(kernel.writes))]
    program = None

    def launch(*args):
        nonlocal program
        if program is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, first = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                       simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert compiler['instruction_counts'](folder)['GATHER'] > 0
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            return first
        for name, value in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


def checked_launch(launch):
    def execute(*args):
        results = launch(*args)
        for result in results:
            assert result.dtype == np.int32
        assert np.all((results[0] == 0) | (results[0] == 1))
        return results

    return execute


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.lighting.render_light_links import kernel as links

    built = {}

    def check(scene, groups=1):
        spec, data = links.bind(**scene)
        key = spec, groups
        if key not in built:
            kernel = built[key] = links.build(spec, G=groups)
            launch = kernel.simulate_batch
            if request.param == 'trn2':
                launch = compiled(kernel, tmp_path_factory.mktemp('links'))
            kernel.simulate_batch = checked_launch(launch)
        kernel = built[key]
        expected = render_light_links(**scene)
        actual = links.unpack(spec, kernel.simulate(data))
        for name, got, want in zip(actual._fields, actual, expected, strict=True):
            for field in want._fields:
                np.testing.assert_array_equal(getattr(got, field), getattr(want, field), strict=True,
                                              err_msg=f'{name}.{field}')
        return actual

    return check


def scene(nenv, width=9, cameras=2, lights=3):
    rng = np.random.default_rng(163 + nenv)
    shape = (nenv, width)
    return dict(instance_id=rng.integers(0, 2**31, shape, dtype=np.int32),
                instance_layer=rng.integers(0, 16, shape, dtype=np.uint64),
                camera_layer=rng.integers(0, 16, (nenv, cameras), dtype=np.uint64),
                light_layer=rng.integers(0, 16, (nenv, lights), dtype=np.uint64),
                enabled=rng.random(shape) < .8, cast_shadow=rng.random(shape) < .5,
                receive_light=rng.random(shape) < .7, light_active=rng.random((nenv, lights)) < .8,
                camera_visible=rng.random((nenv, cameras, width)) < .7)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batches(run, nenv):
    run(scene(nenv))


def test_group_isolation(run):
    frame = dict(instance_id=[[90, 8, 90, 0, 42, 16777217, 2147483647, 19, 51]],
                 instance_layer=[4, 1, 3, 2, 0, 1 << 63, 1 << 31, 1 << 32, (1 << 64) - 1],
                 camera_layer=[1 | (1 << 63), 2 | (1 << 31)], light_layer=[5, 2 | (1 << 32), (1 << 64) - 1],
                 cast_shadow=[True, False, True, False, True, True, False, True, False],
                 receive_light=[False, True, True, True, True, True, True, False, False],
                 light_active=[True, True, False])
    result = run(frame)
    np.testing.assert_array_equal(result.visible.source_offset[0, :, :4], [[1, 2, 5, 8], [2, 3, 6, 8]])
    np.testing.assert_array_equal(result.receivers.count, [[2, 2, 0]])
    np.testing.assert_array_equal(result.casters.instance_id[0, 0, :2], [90, 90])
    np.testing.assert_array_equal(result.casters.source_offset[0, 1, :2], [2, 7])


def test_kernel_frame_tail(run):
    frame = scene(7)
    for name, value in frame.items():
        if name != 'instance_id':
            value.fill(1)
    full = run(frame)
    frame['enabled'][:, ::2] = False
    frame['instance_id'] ^= 0x1234567
    frame['camera_visible'][:, 0] = False
    frame['light_active'][:, 1] = False
    frame['receive_light'][:, 1::4] = False
    frame['cast_shadow'][:, 3::4] = False
    run(frame)
    frame['enabled'].fill(False)
    empty = run(frame)
    for before, after in zip(full, empty, strict=True):
        assert np.all(before.count == 9)
        assert np.all(after.instance_id == -1)


def test_no_camera_visibility(run):
    frame = scene(7)
    frame.update(camera_visible=False, enabled=True, light_active=True, instance_layer=1,
                 light_layer=[1, 0, 1], receive_light=False, cast_shadow=True)
    result = run(frame)
    assert not result.visible.mask.any() and not result.receivers.mask.any()
    assert np.all(result.casters.count[:, (0, 2)] == 9)


def test_one_light_changes(run):
    frame = scene(7)
    frame['light_active'].fill(True)
    frame['light_layer'][:, 1] = 15
    before = run(frame)
    frame['light_active'][::2, 1] = False
    after = run(frame)
    for old, new in zip(before.visible, after.visible, strict=True):
        np.testing.assert_array_equal(old, new)
    for old, new in zip(before[1:], after[1:], strict=True):
        assert old.count[::2, 1].any() and not new.count[::2, 1].any()
        for source, result in zip(old, new, strict=True):
            np.testing.assert_array_equal(source[:, (0, 2)], result[:, (0, 2)])


@pytest.mark.parametrize('sizes', [(0, 2, 3), (1, 0, 1), (8, 1, 0), (131, 2, 1)])
def test_axes(run, sizes):
    run(scene(7, *sizes))


def test_two_members(run):
    run(scene(257, 5, 2, 1), groups=2)
