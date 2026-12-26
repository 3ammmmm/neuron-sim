"""Compare every physical batch and both history keys with the reference, then independent scalar enumeration and hand-computed light budget cases.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.instance_light_budget.reference import instance_light_budget as reference
from neuron_sim.render.lighting.instance_light_budget.reference import instance_light_budget
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support import compiled
from tests.support.chip_probe import resources


def _compile(program, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.output_names))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True, timeout=60)
        return tuple(np.load(path) for path in paths)

    for original, repeated in zip(first, replay(inputs), strict=True):
        assert_array_equal(original, repeated, strict=True)
    return replay


def _check(actual, expected):
    for name in ('source', 'light_id', 'retained', 'count', 'overflow'):
        assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for field in ('instance_id', 'light_id'):
        assert_array_equal(getattr(actual.history, field), getattr(expected.history, field), strict=True)
    assert not np.shares_memory(actual.history.light_id, actual.light_id)
    target = expected.strength
    assert actual.strength.dtype == target.dtype == np.float32 and actual.strength.shape == target.shape
    assert_array_equal(actual.strength[target == 0], 0.)
    error = abs(actual.strength.astype(float) - target)
    ratio = error / ((1 + abs(target.astype(float))) * 16 * np.finfo(np.float32).eps)
    assert ratio.max(initial=0) <= 1, 'strength'


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.instance_light_budget import kernel as device

    programs = {}

    def execute(scene, previous=None):
        actual_old, expected_old = previous or (None, None)
        args = dict(scene, previous=actual_old)
        if request.param == 'nki':
            actual = device.instance_light_budget(**args)
        else:
            spec, data = device.bind(**args)
            if spec not in programs:
                program = device.build(spec)
                assert 0 < program.sbuf_peak <= _conv.CAPACITY
                launch = _compile(program, next(program.batches(data)), tmp_path_factory.mktemp('budget'))
                programs[spec] = program, launch
            program, launch = programs[spec]
            batches = [launch(batch) for batch in program.batches(data)]
            assert len(batches) == (data.nenv + 127) // 128
            fields = {}
            for name, chunks in zip(program.output_names, zip(*batches, strict=True), strict=True):
                host = getattr(data, name)
                value = np.concatenate(chunks)[:data.nenv].reshape(host.shape)
                assert value.dtype == (np.float32 if name == 'strength' else np.int32)
                if name == 'retained':
                    assert np.isin(value, (0, 1)).all()
                fields[name] = value.astype(host.dtype, copy=False)
            actual = device.result(data.replace(**fields))
        expected = reference(**scene, previous=expected_old)
        _check(actual, expected)
        return actual, expected

    return execute


def _scene(envs=7):
    boxes = np.zeros((envs, 3, 6), np.float32)
    boxes[:, :, 0] = [-1, 1, 4]
    boxes[:, :, 3] = .5
    pos = np.zeros((envs, 6, 3), np.float32)
    pos[:, :, 0] = [-1.5, 1.5, 3, 0, -3, 5]
    return dict(world_aabb=boxes, instance_id=[8, 5, 4], receive_mask=1, budget=[3, 2, 1],
                light_id=[71, 11, 33, 22, 18, 56], light_type=2, light_xpos=pos, light_range=6,
                light_intensity=[5, 5, 6, 2, 7, 9], light_mask=1)


def test_ties_full_int32(run):
    scene = _scene(1)
    scene.update(light_type=1, light_intensity=4, light_id=[2**31 - 1, 2**24 + 1, 2**24, 2**24 + 3, 77, 3],
                 light_active=[1, 1, 1, 0, 0, 0])
    actual, _ = run(scene)
    assert_array_equal(actual.source[0, 0], [2, 1, 0])


def test_masks_and_inactive(run):
    scene = _scene()
    high = 2**63
    scene.update(receive_mask=np.array([high, 1, 0], np.uint64),
                 light_mask=np.array([high, high, high | 1, 1, 1, 1], np.uint64),
                 light_active=[1, 0, 1, 1, 1, 0], light_intensity=[5, 999, 6, 0, -1, 999], light_range=2)
    run(scene)


def test_spot_cone(run):
    scene = _scene()
    scene['world_aabb'][:] = [[2, 0, 3, 1, 0, 0], [2, 0, 3, 0, 0, 0], [0, 0, -1, 0, 0, 0]]
    scene['light_xpos'].fill(0)
    direction = np.zeros_like(scene['light_xpos'])
    direction[:, :5, 2] = [3, -1, 1, 1, 2]
    scene.update(light_type=0, light_xdir=direction, outer_angle=[25, 0, 90, 40, 10, 90], light_range=4)
    run(scene)


def test_history_reorder_remove_reset(run):
    scene = _scene()
    scene.update(light_type=1, light_intensity=[9, 8, 7, 6, 5, 4], instance_id=[2**24, 2**24 + 1, 4])
    first, reference_result = run(scene)
    scene.update(light_id=[11, 49, 33, 56, 22, 18], light_intensity=[6, 8, 9, 5, 7, 4],
                 instance_id=[2**24 + 1, 2**24, 6], light_active=[1, 1, 0, 1, 1, 1],
                 retention=.5, reset=np.arange(7) % 2 == 1)
    second, expected = run(scene, (first.history, reference_result.history))
    assert_array_equal(second.light_id[:2, 0, 0], [11, 49])
    assert not second.retained[:, 2].any()
    scene.update(light_id=[71, 11, 33, 22, 18, 56], light_active=True, budget=[1, 3, 0])
    run(scene, (second.history, expected.history))


def test_zero_budget(run):
    scene = _scene()
    first, reference_result = run(scene)
    scene['budget'] = 0
    empty, expected = run(scene, (first.history, reference_result.history))
    assert empty.source.shape == (7, 3, 0) and empty.overflow.any()
    scene.update(budget=3, retention=10.)
    restored, _ = run(scene, (empty.history, expected.history))
    assert not restored.retained.any()


def test_tail_batch(run):
    scene = _scene(129)
    rng = np.random.default_rng(182)
    scene.update(light_type=rng.integers(0, 3, (129, 6)), light_xdir=rng.normal(size=(129, 6, 3)),
                 light_xpos=rng.normal(size=(129, 6, 3)), light_intensity=rng.uniform(.1, 8, (129, 6)),
                 outer_angle=rng.uniform(5, 80, (129, 6)), light_range=rng.uniform(1, 4, (129, 6)),
                 light_active=rng.random((129, 6)) > .15, budget=rng.integers(0, 4, (129, 3)))
    actual, expected = run(scene)
    scene.update(instance_id=[5, 4, 8], retention=.75, reset=np.arange(129) % 3 == 0)
    scene['light_active'][:, ::3] = False
    run(scene, (actual.history, expected.history))


def test_empty_lights(run):
    scene = _scene(1)
    scene.update(light_id=[], light_intensity=[], light_xpos=np.empty((1, 0, 3), np.float32))
    actual, _ = run(scene)
    assert_array_equal(actual.source, -1)
    assert_array_equal(actual.overflow, 0)


def test_identity_and_contribution_faults(run):
    actual, expected = run(_scene())
    for field in ('source', 'light_id', 'strength'):
        broken = getattr(actual, field).copy()
        broken[:, 0, :2] = broken[:, 0, 1::-1]
        with pytest.raises(AssertionError, match=field):
            _check(actual._replace(**{field: broken}), expected)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _enumerate(scene, previous, retention, reset):
    bounds = scene['world_aabb'].astype(float)
    positions = scene['light_xpos'].astype(float)
    directions = scene['light_xdir'].astype(float)
    limits = scene['budget']
    slots = (*limits.shape, int(limits.max()))
    sources = np.full(slots, -1, np.int32)
    ids = np.full(slots, -1, np.int32)
    strengths = np.zeros(slots)
    retained = np.zeros(slots, bool)
    counts = np.zeros_like(limits, np.int32)
    overflow = np.zeros_like(counts)
    for env, row in np.ndindex(limits.shape):
        center, half = np.split(bounds[env, row], 2)
        old = previous.get((env, scene['instance_id'][env, row]), ()) if not reset[env] else ()
        candidates = []
        for col, point in enumerate(positions[env]):
            if not scene['light_active'][env, col] or not scene['receive_mask'][env, row] & scene['light_mask'][col]:
                continue
            kind = scene['light_type'][col]
            value = float(scene['light_intensity'][env, col])
            if kind != 1:
                nearest = [min(max(coord, low), high) for coord, low, high in
                           zip(point, center - half, center + half, strict=True)]
                distance = math.dist(nearest, point)
                if distance > scene['light_range'][col]:
                    continue
                value /= 1 + sum((coord - near)**2 for coord, near in zip(point, nearest, strict=True))
            if kind == 0:
                axis = directions[env, col]
                length = math.hypot(*axis)
                if not length:
                    continue
                offset = center - point
                separation = math.hypot(*offset)
                radius = math.hypot(*half)
                if separation > radius:
                    cosine = float(offset @ axis) / (separation * length)
                    angle = math.acos(max(-1, min(1, cosine)))
                    if angle > math.radians(scene['outer_angle'][col]) + math.asin(radius / separation):
                        continue
            if value > 0:
                identity = scene['light_id'][env, col]
                was_selected = identity in old
                priority = value * (1 + retention if was_selected else 1)
                candidates.append((-priority, identity, col, value, was_selected))
        chosen = sorted(candidates)[:limits[env, row]]
        counts[env, row] = len(chosen)
        overflow[env, row] = len(candidates) - len(chosen)
        for slot, (_, identity, col, value, was_selected) in enumerate(chosen):
            index = env, row, slot
            sources[index], ids[index], strengths[index], retained[index] = col, identity, value, was_selected
    return sources, ids, strengths, retained, counts, overflow


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_enumeration(dtype, nenv, record_property):
    rng = np.random.default_rng(8200 + nenv)
    instances, lights = (nenv, 6), (nenv, 17)

    def grid(shape, low, high):
        return rng.integers(low, high, shape).astype(dtype) / 8

    scene = dict(
        world_aabb=np.concatenate((grid((*instances, 3), -20, 21), grid((*instances, 3), 0, 9)), axis=-1),
        instance_id=rng.permuted(np.broadcast_to(np.arange(6) + 50, instances), axis=1),
        receive_mask=rng.integers(0, 16, instances), budget=rng.integers(0, 7, instances),
        light_id=rng.permuted(np.broadcast_to(np.arange(17) * 9 + 2, lights), axis=1),
        light_type=np.arange(17) % 3, light_active=rng.random(lights) > .15,
        light_mask=rng.integers(1, 16, 17), light_intensity=grid(lights, 0, 91),
        light_xpos=grid((*lights, 3), -24, 25), light_xdir=grid((*lights, 3), -8, 9),
        light_range=grid(17, 15, 50), outer_angle=rng.integers(10, 81, 17),
    )
    previous = None
    old = {}
    reset = np.arange(nenv) % 4 == 2
    for frame in range(2):
        expected = _enumerate(scene, old, .5, reset)
        actual = instance_light_budget(**scene, previous=previous, retention=.5, reset=reset)
        for index in (0, 1, 3, 4, 5):
            assert_array_equal(actual[index], expected[index], strict=True)
        assert_array_equal(actual.history.instance_id, scene['instance_id'])
        assert_array_equal(actual.history.light_id, expected[1])
        assert actual.strength.dtype == dtype
        reference = expected[2]
        assert_array_equal(actual.strength[reference == 0], 0)
        if dtype == np.float64:
            assert_array_equal(actual.strength, reference)
        else:
            error = np.abs(actual.strength.astype(float) - reference) / (np.abs(reference) + 1)
            ratio = error.max(initial=0) / (16 * np.finfo(dtype).eps)
            record_property(f'frame_{frame}_max_ratio', float(ratio))
            assert ratio <= 1
        previous = actual.history
        old = {(env, scene['instance_id'][env, row]): set(expected[1][env, row])
               for env, row in np.ndindex(instances)}
        scene['light_xpos'] += grid((*lights, 3), -3, 4)
        scene['light_active'][:, ::4] = False
        scene['instance_id'] = scene['instance_id'][:, ::-1]
        scene['budget'] = rng.integers(0, 5, instances)


def test_independent_instance_order(dtype):
    transforms = np.broadcast_to(np.eye(4, dtype=dtype), (1, 2, 4, 4)).copy()
    transforms[0, :, 0, 3] = [-1, 1]
    visible = render_visibility(transforms, [0, 0, 0, .5, 0, 0], np.eye(4)[None, None], [3, 8], 1, 1, True)
    result = instance_light_budget(visible.world_aabb, [3, 8], 1, 2, light_id=[91, 7], light_type=2,
                                   light_xpos=[[[-1.5, 0, 0], [1.5, 0, 0]]], light_range=2,
                                   light_intensity=5, light_mask=1)
    assert_array_equal(result.source, [[[0, 1], [1, 0]]])
    assert_array_equal(result.light_id, [[[91, 7], [7, 91]]])
    assert_array_equal(result.strength, [[[5, 1], [5, 1]]])


def test_range_and_masks(dtype):
    high = 1 << 48
    result = instance_light_budget(np.array([[[0, 0, 0, 3, 1, 0]] * 3], dtype), [1, 2, 3], [high, 1, 0],
                                   [4, 1, 2], light_id=[10, 11, 12, 13, 14, 15], light_type=[2, 2, 2, 1, 1, 1],
                                   light_xpos=[[[6, 5, 0], [6, 5, 1], [2, 0, 0], [99, 0, 0], [0, 0, 0], [0, 0, 0]]],
                                   light_range=[5, 5, 0, 0, 0, 0], light_mask=[high, high, high, 1, high, high],
                                   light_intensity=[26, 55, 3, 7, 0, 99], light_active=[1, 1, 1, 1, 1, 0])
    assert_array_equal(result.light_id, [[[12, 10, -1, -1], [13, -1, -1, -1], [-1] * 4]])
    assert_array_equal(result.strength, [[[3, 1, 0, 0], [7, 0, 0, 0], [0] * 4]])
    assert_array_equal(result.count, [[2, 1, 0]])
    assert_array_equal(result.overflow, 0)


def test_spot_extent_and_axis(dtype):
    boxes = np.array([[[2, 0, 3, 1, 0, 0], [2, 0, 3, 0, 0, 0], [0, 0, -1, 0, 0, 0],
                       [0, 0, 5, 0, 0, 0], [0, 0, 1, 0, 0, 0]]], dtype)
    result = instance_light_budget(boxes, np.arange(5), 1, 1, light_type=0, light_id=[4, 5], light_mask=1,
                                   light_xpos=np.zeros((1, 2, 3)), light_xdir=[[[0, 0, 3], [0, 0, 0]]],
                                   light_range=4, outer_angle=25, light_intensity=[22, 99])
    assert_array_equal(result.light_id[..., 0], [[4, -1, -1, -1, 4]])
    assert_array_equal(result.strength[..., 0], [[2, 0, 0, 0, 11]])
    assert_array_equal(result.overflow, 0)


def _direct(dtype, ids, intensity, budget=1, instances=(9,), nenv=1, **options):
    return instance_light_budget(np.zeros((nenv, len(instances), 6), dtype), instances, 1, budget,
                                 light_id=ids, light_type=1, light_xpos=np.zeros((nenv, len(ids), 3)),
                                 light_mask=1, light_range=0, light_intensity=intensity, **options)


def test_tie_and_reorder(dtype):
    first = _direct(dtype, [73, 12, 31], 2, 2)
    second = _direct(dtype, [31, 73, 12], 2, 2, previous=first.history)
    for result in (first, second):
        assert_array_equal(result.light_id, [[[12, 31]]])
        assert_array_equal(result.overflow, [[1]])
    assert_array_equal(first.source, [[[1, 2]]])
    assert_array_equal(second.source, [[[2, 0]]])


def test_retention_by_identity(dtype):
    first = _direct(dtype, [40, 10], [8, 7], instances=[9, 6], budget=[1, 0], nenv=2)
    first.light_id.fill(-1)
    options = dict(previous=first.history, instances=[6, 9, 3], nenv=2, reset=[False, True])
    held = _direct(dtype, [10, 40], [9, 8], retention=.25, **options)
    assert_array_equal(held.light_id[..., 0], [[10, 40, 10], [10, 10, 10]])
    assert_array_equal(held.retained[..., 0], [[False, True, False], [False] * 3])
    assert_array_equal(held.strength[..., 0], [[9, 8, 9], [9] * 3])
    assert_array_equal(_direct(dtype, [10, 40], [9, 8], **options).light_id, 10)
    assert_array_equal(_direct(dtype, [10, 40], [11, 8], retention=.25, **options).light_id, 10)


@pytest.mark.parametrize('change', ['remove', 'inactive', 'replace', 'zero'])
def test_history_invalidation(dtype, change):
    old = _direct(dtype, [6, 8], [7, 6]).history
    ids = [8] if change == 'remove' else [6, 8]
    active = [False, True] if change == 'inactive' else True
    current = _direct(dtype, ids, 2 if change == 'remove' else [1, 2], budget=0 if change == 'zero' else 1,
                      previous=old, retention=10, instances=[12 if change == 'replace' else 9], light_active=active)
    assert_array_equal(current.retained, False)
    if change == 'zero':
        assert current.source.shape == (1, 1, 0)
        assert_array_equal(current.count, [[0]])
        assert_array_equal(current.overflow, [[2]])
    else:
        assert_array_equal(current.light_id, [[[8]]])
    restored = _direct(dtype, [6, 8], [2, 3], previous=current.history, retention=10)
    assert_array_equal(restored.light_id, [[[8]]])


def test_empty_tables(dtype):
    empty = _direct(dtype, [], [], budget=3)
    assert_array_equal(empty.source, [[[-1] * 3]])
    assert_array_equal(empty.light_id, [[[-1] * 3]])
    assert_array_equal(empty.count, [[0]])
    assert_array_equal(empty.overflow, [[0]])
    assert _direct(dtype, [1], 1, instances=[]).count.shape == (1, 0)
