"""Exercise one dynamic decal program in both the NKI and physical trn2 simulators, then closed-form box projections, signed tangent frames and alpha-over examples."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.export.render_instances.reference import run as reference_run
from neuron_sim.render.texture.surface_decal.reference import surface_decal
from neuron_sim.render.texture.surface_decal.reference import surface_decal as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def frame(nenv):
    args = scene(np.float32, (nenv, 2, 4), count=2)
    args['atlas'].append(np.array([[[64, 128, 255]]], np.uint8))
    args['layout'][0].append((0, 0, 1, 1))
    surface = (0, (2, -1), (-.25, 1.25), ('repeat', 'mirror'))
    args['bindings'].append((None, None, surface))
    args['constants'] = np.concatenate((args['constants'], np.full((1, 3, 3), .375, np.float32)))
    args['position'][:, 0, :, :2] = [[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]]
    args['position'][:, 1, :, :2] = [[0, 0], [-.875, -.75], [1.125, 0], [.25, .125]]
    args['material'][:] = [[.25, .5, .125], [.75, .25, .5]]
    return args


def compare(args, batches):
    from neuron_sim.render.texture.surface_decal import kernel as decal

    expected = reference(**args)
    nenv = len(args['valid'])
    assert len(batches) == (nenv + 127) // 128
    outputs = []
    for name, parts, target, width in zip(decal.BINDING.writes, zip(*batches, strict=True), expected,
                                          (6, 3, 1, 1, 2), strict=True):
        for part in parts:
            assert part.shape == (128, 1, 8, width)
            assert part.dtype == (np.int32 if name == 'source' else np.float32)
        actual = np.concatenate(parts)[:nenv].reshape(target.shape)
        outputs.append(actual)
        if name == 'source':
            assert_array_equal(actual, target)
            continue
        fixed = (target == 0) | (target == 1) | ~np.isfinite(target) | (expected.source < 0).reshape(
            expected.source.shape + (1,) * (target.ndim - expected.source.ndim))
        assert_array_equal(actual[fixed], target[fixed])
        value = target[~fixed].astype(np.float64)
        error = np.abs(actual[~fixed] - value)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
        assert ratio.max(initial=0) <= 1
    return decal.SurfaceDecal(*outputs)


def compiled(program, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *next(program.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert compiler['instruction_counts'](folder)['GATHER'] >= 4
    compare(frame(7), [first])
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.surface_decal import kernel as decal

    spec, data = decal.bind(**frame(7))
    program = decal.build(spec)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    launch = program.simulate_batch
    if request.param == 'trn2':
        launch = compiled(program, data, tmp_path_factory.mktemp('box'))

    def evaluate(args):
        current, bound = decal.bind(**args)
        assert current == spec
        return compare(args, [launch(*batch) for batch in program.batches(bound)])

    return evaluate


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_motion_and_undo(run, nenv):
    args = frame(nenv)
    first = run(args)
    assert_array_equal(first.material[0, 0, :, 0], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    args['world'][:, 0, 0, 3] = np.arange(nenv) % 3 - 1
    args['position'][:, 1, :, 0] += .25
    args['visible'][1::3, 0] = False
    moved = run(args)
    assert_array_equal(moved.material[0, 0, 0, 0], [0, 1, 0])
    if nenv == 129:
        assert moved.source[128, 0, 0] == -1
        assert moved.source[128, 0, 1] == 0
    args['object_mask'][:] = False
    removed = run(args)
    assert_array_equal(removed.material, args['material'])
    assert_array_equal(removed.world_normal, args['normal'])
    assert_array_equal(removed.coverage, 0)
    assert_array_equal(removed.source, -1)


def test_overlap_order(run):
    args = frame(1)
    args['object_mask'][:, 0] = True
    args['opacity'][:] = [.5, .25]
    args['world'][0, 1, 0, 3] = -1
    args['material'].fill(0)
    forward = run(args)
    args['order'][:] = [1, 0]
    reverse = run(args)
    assert_array_equal(forward.material[0, 0, 0, 0], [.375, 0, .25])
    assert_array_equal(reverse.material[0, 0, 0, 0], [.5, 0, .125])
    assert (forward.source[0, 0, 0], reverse.source[0, 0, 0]) == (1, 0)
    assert_array_equal(forward.layer_alpha, reverse.layer_alpha)
    assert forward.coverage[0, 0, 0] == .625
    assert np.any(forward.world_normal != reverse.world_normal)


def test_clip_and_facing(run):
    args = frame(7)
    args['normal'][0, 0] = [[0, 0, -1], [.6, 0, -.8], [0, 0, 0], [.6, 0, .8]]
    args['position'][1, 0, :, 2] = [-.375, -.25, .75, .875]
    args['position'][2, 0, :, 0] = [-1, 1, -1.125, 1.125]
    args['geomid'][3, 0] = [-1, 1, 2, 3]
    args['valid'][4] = False
    args['world'][5, 0, 1, 1] = 0
    args['world'][6, 0, 2, 3] = np.inf
    result = run(args)
    assert_array_equal(result.source[:4, 0], [[-1, -1, -1, 0], [-1, 0, 0, -1], [0, 0, -1, -1], [-1, 1, -1, -1]])
    assert_array_equal(result.source[4:], -1)
    args['edge'][:] = .5
    args['opacity'][:] = .5
    args['depth'][:] = [.125, .5]
    args['position'][0, 1, :, 2] = .25
    assert abs(float(run(args).coverage[0, 1, 1]) - .125) <= 16 * np.finfo(np.float32).eps * 1.125


def test_mirror_and_rotation(run):
    args = frame(7)
    args['world'][:, 0, :3] = [[0, 0, .5, 4], [2, 0, 0, 5], [0, -4, 0, 6]]
    args['position'][:, 0] = [[4.25, 4, 8], [4, 6, 8], [4.5, 4, 8], [4, 5, 6]]
    args['normal'][:] = [1, 0, 0]
    assert_array_equal(run(args).world_normal[0, 0, :3], [[0, 1, 0], [0, 0, -1], [1, 0, 0]])
    args['world'][:, 0, 2, 1] = 4
    args['position'][:, 0, :, 2] = 4
    assert_array_equal(run(args).world_normal[0, 0, 1], [0, 0, 1])


def test_atlas_and_masks(run):
    args = frame(129)
    args['matid'][:] = [2, 0]
    args['lod'][:] = [.25, .625]
    args['geomid'][::2, 1] = 1
    args['geomid'][128, 0] = 1
    before = run(args)
    args['atlas'][0][:, :2] *= .5
    args['atlas'][1][0, 0] = [255, 0, 128]
    args['constants'][2, 0] = [.125, .25, .375]
    after = run(args)
    assert np.any(after.material[128, 0] != before.material[128, 0])
    assert np.any(after.material[0, 0, :, 1] != before.material[0, 0, :, 1])
    assert_array_equal(after.world_normal[0, 0], args['normal'][0, 0])
    args['lod'][0] = np.nan
    args['matid'][1] = -1
    assert_array_equal(run(args).source, -1)


def test_normal_fallback(run):
    args = frame(1)
    args['opacity'][0] = .5
    args['atlas'][0][0, 2:] = [[.5, .5, 0], [.5, .5, .5]]
    args['atlas'][0][1, 2] = [np.nan, .5, 1]
    args['position'][0, 1, 0, 0] = np.nan
    result = run(args)
    assert_array_equal(result.world_normal[0, 0, :3], args['normal'][0, 0, :3])
    assert_array_equal(result.source[0, 0], 0)
    assert result.source[0, 1, 0] == -1


def test_oblique_projectors(run):
    args = frame(129)
    rng = np.random.default_rng(178)
    args['position'][:] = rng.uniform(-.8, .8, args['position'].shape)
    args['normal'][:] = [.36, -.48, .8]
    args['world'][:, 0, :3, :3] = [[.96, 0, .39], [0, -.875, 0], [-.72, 0, .52]]
    args['world'][:, 1, :3, :3] = [[.75, 0, 0], [0, .8, -.9], [0, .6, 1.2]]
    args['world'][:, :, :3, 3] = rng.uniform(-.3, .3, (129, 2, 3))
    args['object_mask'][:, 0] = True
    args['opacity'][:] = [.71, .43]
    args['edge'][:] = [.3, .22]
    args['lod'][:] = [.37, .83]
    args['atlas'][0][:, 2:] = rng.uniform(.55, .95, (2, 2, 3))
    result = run(args)
    assert set(result.source.flat) == {-1, 0, 1}
    assert np.any((result.layer_alpha > 0).all(axis=-1))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,), count=1):
    def batch(value):
        return np.broadcast_to(np.asarray(value, dtype), shape + np.shape(value)).copy()

    def binding(index):
        return index, (1, 1), (0, 0), ('clamp', 'clamp')

    image = np.array([[[1, 0, 0], [0, 1, 0], [1, .5, .5], [.5, 1, .5]],
                      [[0, 0, 1], [1, 1, 1], [.5, .5, 1], [0, .5, .5]]], dtype)
    constants = np.array([[[0, 0, 0], [0, 0, 0], [1, .5, 0]],
                          [[0, 0, 1], [0, 0, 0], [0, .5, 1]]], dtype)
    return dict(position=batch([-.5, -.5, 0]), normal=batch([0, 0, 1]),
                material=batch([[0, 0, 0], [0, 0, 0]]), geomid=np.zeros(shape, int), valid=np.ones(shape, bool),
                world=np.broadcast_to(np.eye(4, dtype=dtype), (shape[0], count, 4, 4)).copy(),
                visible=np.ones((shape[0], count), bool), depth=np.tile(np.array([-.25, .75], dtype), (count, 1)),
                edge=np.zeros(count, dtype), opacity=np.ones(count, dtype), object_mask=np.eye(count, 3, dtype=bool),
                order=np.arange(count), matid=np.arange(count), lod=np.zeros(count, dtype), atlas=[image],
                layout=[[(0, 0, 2, 2)], [(0, 2, 2, 2)]], constants=constants,
                bindings=[(binding(0), binding(1), None), (None, binding(1), None)])


def check(inputs, color, params, normal, source, coverage, alpha):
    shape = inputs['valid'].shape
    dtype = inputs['position'].dtype
    before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = surface_decal(**inputs)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value, strict=True)
    expected_source = np.broadcast_to(np.asarray(source, np.intp), shape)
    np.testing.assert_array_equal(result.source, expected_source, strict=True)
    missed = expected_source == -1
    np.testing.assert_array_equal(result.material[missed], inputs['material'][missed], strict=True)
    np.testing.assert_array_equal(result.world_normal[missed], inputs['normal'][missed], strict=True)
    assert result.material.shape == (*shape, 2, 3)
    for actual, expected, suffix in (
        (result.material[..., 0, :], color, (3,)), (result.material[..., 1, :], params, (3,)),
        (result.world_normal, normal, (3,)), (result.coverage, coverage, ()),
        (result.layer_alpha, alpha, (inputs['order'].size,)),
    ):
        assert actual.dtype == dtype and actual.shape == shape + suffix
        target = np.broadcast_to(np.asarray(expected, np.float64), actual.shape)
        ratio = np.abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert np.max(ratio, initial=0) <= 1
        endpoints = (target == 0) | (target == 1)
        np.testing.assert_array_equal(actual[endpoints], target[endpoints])


def unit(vector):
    return vector / np.linalg.norm(vector)


def test_plane_texels_and_filter(dtype):
    inputs = scene(dtype, (1, 5))
    inputs['position'][0, :, :2] = [[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5], [0, 0]]
    check(inputs, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [.5, .5, .5]], [1, .5, 0],
          [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], unit([0, 1, 1])], 0, 1, 1)


def test_asymmetric_depth_and_hard_edges(dtype):
    inputs = scene(dtype, (1, 6, 257))
    distance = np.arange(-128, 129) / 256
    for face, limit in enumerate([-1, 1, -1, 1, -.25, .75]):
        inputs['position'][0, face, :, face // 2] = limit + np.sign(limit) * distance
    colors = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 0]])
    hit = distance <= 0
    check(inputs, colors[:, None] * hit[:, None], hit[:, None] * [1, .5, 0],
          np.where(hit[:, None], colors[:, None], [0, 0, 1]), np.where(hit, 0, -1), hit, hit[:, None])


def test_facing_sweep(dtype):
    inputs = scene(dtype, (1, 257))
    inputs['bindings'][0] = (inputs['bindings'][0][0], None, None)
    height = np.arange(-128, 129) / 160
    inputs['normal'][0, :, 0] = np.sqrt(1 - height**2)
    inputs['normal'][0, :, 2] = height
    direction = inputs['normal'].astype(float)
    cosine = np.maximum(0, direction[..., 2] / np.linalg.norm(direction, axis=-1))
    check(inputs, cosine[..., None] * [1, 0, 0], cosine[..., None] * [1, .5, 0], direction,
          np.where(height > 0, 0, -1), cosine, cosine[..., None])


def test_rejected_surfaces_preserved(dtype):
    inputs = scene(dtype, (1, 14))
    inputs['material'][:] = [[.25, .5, 1], [1, .25, .125]]
    inputs['position'][0, :7] = [[-1.125, 0, 0], [1.125, 0, 0], [0, -1.125, 0], [0, 1.125, 0],
                                 [0, 0, -.375], [0, 0, .875], [np.nan, 0, 0]]
    inputs['normal'][0, 7:10] = [[0, 0, -1], [.6, 0, -.8], [0, 0, 0]]
    inputs['geomid'][0, 10:13] = [1, -1, 3]
    inputs['valid'][0, 13] = False
    inputs['object_mask'][0, -1] = True
    check(inputs, [.25, .5, 1], [1, .25, .125], inputs['normal'], -1, 0, 0)


def test_edge_ramp_and_opacity(dtype):
    inputs = scene(dtype, (1, 4))
    inputs['position'][0, :, :2] = [[-1.125, -.5], [-.875, -.75], [-.5, -.75], [-.5, -.5]]
    inputs['edge'][:] = .5
    inputs['opacity'][:] = .5
    inputs['material'][..., 0, :] = [0, 0, 1]
    weight = np.array([0, .125, .25, .5])
    check(inputs, [[item, 0, 1-item] for item in weight], weight[:, None] * [1, .5, 0],
          [unit([item, 0, 1-item]) for item in weight], [-1, 0, 0, 0], weight, weight[:, None])


def test_sloped_receiver(dtype):
    inputs = scene(dtype)
    inputs['normal'][:] = [.6, 0, .8]
    horizontal, _, vertical = unit(inputs['normal'][0].astype(float))
    tangent = np.array([vertical, 0, -horizontal])
    expected = unit(vertical * tangent + (1 - vertical) * inputs['normal'][0].astype(float))
    check(inputs, [vertical, 0, 0], [vertical, vertical / 2, 0], expected, 0, vertical, vertical)


@pytest.mark.parametrize('sign', [-1, 1])
def test_rotated_scaled_instance(dtype, sign):
    inputs = scene(dtype, (1, 3))
    pose = reference_run(np.zeros((1, 1, 3), dtype), np.eye(3, dtype=dtype)[None, None], np.array([-1]),
                         np.array([[4, 5, 6]], dtype), np.array([[[0, 0, 1], [1, 0, 0], [0, 1, 0]]], dtype),
                         np.array([[2, 4 * sign, .5]], dtype), np.array([12]))
    inputs.update(world=pose.world, visible=pose.visible)
    inputs['position'][0] = [[4.25, 4, 6-2*sign], [4, 6, 6-2*sign], [4.5, 4, 6-2*sign]]
    inputs['normal'][:] = [1, 0, 0]
    check(inputs, [[1, 0, 0], [0, 1, 0], [0, 0, 0]], [[1, .5, 0], [1, .5, 0], [0, 0, 0]],
          [[0, 1, 0], [0, 0, sign], [1, 0, 0]], [0, 0, -1], [1, 1, 0], [[1], [1], [0]])


@pytest.mark.parametrize('reverse', [False, True])
def test_reference_overlap_order(dtype, reverse):
    inputs = scene(dtype, count=2)
    inputs['object_mask'][:, 0] = True
    inputs['world'][0, 1, 0, 3] = -1
    inputs['opacity'][:] = [.5, .25]
    if reverse:
        inputs['order'][:] = [1, 0]
        color = [.5, 0, .125]
        expected = unit(unit([0, 1, 3]) + [1, 0, 0])
    else:
        color = [.375, 0, .25]
        expected = unit(3 * unit([1, 0, 1]) + [0, 1, 0])
    check(inputs, color, [color[0], .3125, color[2]], expected, int(not reverse), .625, [.5, .25])


def test_object_routing_and_missing_map(dtype):
    inputs = scene(dtype, (1, 3), 2)
    inputs['geomid'][:] = [1, 2, 0]
    inputs['bindings'][1] = (None, None, None)
    check(inputs, [[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[0, .5, 1], [0, 0, 0], [1, .5, 0]],
          [[0, 0, 1], [0, 0, 1], [1, 0, 0]], [1, -1, 0], [1, 0, 1], [[0, 1], [0, 0], [1, 0]])


def test_normal_fallback_over_existing_decal(dtype):
    inputs = scene(dtype, (1, 2), 2)
    inputs['object_mask'][:, 0] = True
    inputs['opacity'][1] = .5
    inputs['position'][0, 1, 0] = .5
    inputs['atlas'][0][1, 2:] = [[0, .5, .5], [.5, .5, .5]]
    inputs['world'][0, 1, 1, 3] = -1
    check(inputs, [[.5, 0, .5], [0, .5, .5]], [.5, .5, .5], [[1, 0, 0], [0, 1, 0]], 1, 1, [1, .5])


def test_empty_stack(dtype):
    inputs = scene(dtype, count=0)
    check(inputs, 0, 0, [0, 0, 1], -1, 0, [])


def test_disabled_projectors(dtype):
    inputs = scene(dtype, (4,))
    inputs['world'][0, 0, 1, 1] = 0
    inputs['world'][1, 0, 2, 2] = -1
    inputs['world'][2, 0, 0, 3] = np.inf
    inputs['visible'][3] = False
    check(inputs, 0, 0, [0, 0, 1], -1, 0, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moving_surface(dtype, nenv):
    inputs = scene(dtype, (nenv, 1, 2))
    inputs['world'][:, 0, 0, 3] = np.arange(nenv) % 5
    inputs['visible'][:, 0] = np.arange(nenv) % 7 != 3
    for step in range(3):
        phase = (np.arange(nenv * 2).reshape(nenv, 1, 2) + step) % 3
        inputs['position'][..., 0] = phase - .5 + inputs['world'][:, 0, 0, 3, None, None]
        inputs['normal'][..., 2] = np.where(phase == 1, -1, 1)
        hit = (phase == 0) & inputs['visible'][:, :, None]
        mask = hit[..., None]
        check(inputs, mask * [1, 0, 0], mask * [1, .5, 0], np.where(mask, [1, 0, 0], inputs['normal']),
              np.where(hit, 0, -1), hit, mask)


@pytest.mark.parametrize('order', [[0, 0], [1, 2], [-1, 0], [0]])
def test_bad_order(dtype, order):
    inputs = scene(dtype, count=2)
    inputs['order'] = np.array(order)
    with pytest.raises(ValueError, match='order|settings'):
        surface_decal(**inputs)


@pytest.mark.parametrize('mask, error', [(np.ones((2, 3), int), TypeError), (np.ones((3, 2), bool), ValueError)])
def test_bad_object_mask(dtype, mask, error):
    with pytest.raises(error, match='object_mask'):
        surface_decal(**dict(scene(dtype, count=2), object_mask=mask))
