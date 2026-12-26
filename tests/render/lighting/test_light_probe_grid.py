"""Compare both NKI execution paths directly with the float32 probe reference, then closed-form probe fields and hand-computed corner contributions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.lighting.light_probe_grid.reference import light_probe_grid as reference
from neuron_sim.render.lighting.light_probe_grid.reference import light_probe_grid
from tests.support import compiled
from tests.support.chip_probe import resources


def kernel_scene(points, grid=(2, 2, 2)):
    position = np.array(points, np.float32)
    normal = np.zeros_like(position)
    normal[..., 2] = 1
    return dict(origin=np.zeros(3, np.float32), spacing=np.ones(3, np.float32),
                coeff=np.zeros((*grid, 4, 3), np.float32), probe_valid=np.ones(grid, bool),
                occlusion=np.zeros(grid, np.float32), position=position, normal=normal,
                valid=np.ones(position.shape[:-1], bool))


def compiled_batch(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    counts = compiler['instruction_counts'](folder)
    assert stats['instructions'] == kernel.instructions
    assert counts['GATHER'] >= 14
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return outputs


def kernel_check(rgb, sampled, expected):
    target, mask = expected
    np.testing.assert_array_equal(sampled, mask, strict=True)
    assert rgb.dtype == target.dtype == np.float32 and rgb.shape == target.shape
    np.testing.assert_array_equal(rgb[~mask].view(np.uint32), 0)
    error = np.abs(rgb.astype(float) - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float))))
    assert ratio.max() <= 1


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.light_probe_grid import kernel as probes

    def execute(args, group=1):
        spec, data = probes.bind(**args)
        kernel = probes.build(spec, G=group)
        assert kernel.instructions['GpSimd'] >= 14 * group and kernel.instructions['DMA'] == 10
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for index, inputs in enumerate(kernel.batches(data)):
            if request.param == 'compiled':
                outputs = compiled_batch(kernel, inputs, tmp_path / str(index))
            else:
                outputs = kernel.simulate_batch(*inputs)
            assert outputs[0].dtype == np.float32
            assert outputs[1].dtype == np.int32 and np.isin(outputs[1], [0, 1]).all()
            batches.append(outputs)
        rgb, sampled = (np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv].astype(host.dtype, copy=False)
                        for parts, host in zip(zip(*batches, strict=True), (data.rgb, data.sampled), strict=True))
        kernel_check(rgb, sampled, reference(**args))
        return rgb, sampled

    return execute


def test_cell_crossing(run):
    args = kernel_scene([[[-3, 2, 5], [-1.25, 2.25, 8], [-1, 2.25, 8], [-.75, 2.25, 8], [3, 3, 17]]], (4, 3, 4))
    args['origin'][:] = [-3, 2, 5]
    args['spacing'][:] = [2, .5, 4]
    xyz = np.moveaxis(np.indices((4, 3, 4)), 0, -1)
    args['coeff'][..., 0, :] = args['origin'] + xyz * args['spacing']
    rgb, sampled = run(args)
    assert sampled.all()
    np.testing.assert_array_equal(rgb, args['position'])


def test_wrong_neighbor(run):
    args = kernel_scene([[.25, .5, .875]])
    args['coeff'][1, 0, 0, 0] = [64, -128, 32]
    rgb, sampled = run(args)
    np.testing.assert_array_equal(rgb, [[1, -2, .5]])
    wrong = reference(**dict(args, coeff=args['coeff'].swapaxes(0, 2)))
    with pytest.raises(AssertionError):
        kernel_check(rgb, sampled, wrong)


def test_direction(run):
    args = kernel_scene(np.full((1, 5, 3), .5))
    args['normal'][:] = [[1e30, 0, 0], [0, -1e-30, 0], [0, 0, 3], [-2, 3, 6], [2, -3, -6]]
    args['coeff'][:] = [[1, 2, 3], [7, 0, 14], [0, 7, 0], [7, 0, -7]]
    rgb, sampled = run(args)
    assert sampled.all() and rgb.min() < 0 and rgb.max() > 1


def test_occlusion(run):
    args = kernel_scene([[.25, .5, 0]])
    args['coeff'][:] = np.nan
    args['coeff'][0, 0, 0] = [[1, 2, 3], [0, 0, 0], [0, 0, 0], [4, 0, 0]]
    args['coeff'][1, 1, 0] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 5]]
    args['probe_valid'][0, 1, 0] = False
    args['occlusion'][1, 0, 0] = 1
    args['occlusion'][1, 1, 0] = .5
    run(args)


def test_kernel_empty_support_and_black(run):
    args = kernel_scene(np.full((7, 3), .5), (7, 2, 2, 2))
    args['probe_valid'][:3] = False
    args['occlusion'][3:6] = 1
    args['coeff'][:6] = np.nan
    rgb, sampled = run(args)
    np.testing.assert_array_equal(rgb, 0)
    np.testing.assert_array_equal(sampled, [False] * 6 + [True])


def test_invalid_and_singleton_edge(run):
    args = kernel_scene([[[-.1, 0, 0], [0, .01, 0], [0, 0, 3], [np.inf, 0, 0], [np.nan, 0, 0],
                          [0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 2]]], (2, 1, 3))
    args['normal'][0, 5] = 0
    args['normal'][0, 6, 1] = np.nan
    args['valid'][0, 7] = False
    args['coeff'][..., 0, :] = [1, -2, 3]
    rgb, sampled = run(args)
    np.testing.assert_array_equal(sampled, [[False] * 8 + [True]])
    np.testing.assert_array_equal(rgb[0, -1], [1, -2, 3])


@pytest.mark.parametrize('group', [1, 2])
def test_dynamic_129(run, group):
    rng = np.random.default_rng(172)
    grid = (129, 4, 3, 2)
    args = kernel_scene(np.zeros((129, 2, 3, 3)), grid)
    args['origin'][:] = [-1.2, .3, 2.4]
    args['spacing'][:] = [.7, 2.1, .3]
    args['position'][:] = args['origin'] + rng.uniform(0, [3, 2, 1], args['position'].shape) * args['spacing']
    args['normal'][:] = rng.normal(size=args['normal'].shape)
    args['coeff'][:] = rng.uniform(-1, 1, args['coeff'].shape)
    args['probe_valid'][:] = rng.random(grid) > .25
    args['occlusion'][:] = rng.random(grid)
    args['valid'][:] = rng.random(args['valid'].shape) > .1
    rgb, sampled = run(args, group)
    assert sampled[-1].any() and not np.array_equal(rgb[-1], rgb[0])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, points, grid=(2, 2, 2)):
    position = np.array(points, dtype)
    normal = np.zeros_like(position)
    normal[..., 2] = 1
    return dict(origin=np.zeros(3, dtype), spacing=np.ones(3, dtype), coeff=np.zeros((*grid, 4, 3), dtype),
                probe_valid=np.ones(grid, bool), occlusion=np.zeros(grid, dtype), position=position,
                normal=normal, valid=np.ones(position.shape[:-1], bool))


def check(data, expected, mask=True):
    with np.errstate(all='raise'):
        rgb, sampled = light_probe_grid(**data)
    dtype = data['position'].dtype
    expected = np.broadcast_to(np.asarray(expected, np.float64), data['position'].shape)
    mask = np.broadcast_to(mask, expected.shape[:-1])
    np.testing.assert_array_equal(sampled, mask, strict=True)
    assert rgb.dtype == dtype and rgb.shape == expected.shape
    np.testing.assert_array_equal(rgb[~mask], np.zeros_like(rgb[~mask]))
    ratio = np.abs(rgb.astype(float) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1


def test_constant_field(dtype):
    data = scene(dtype, [[[0, 0, 0], [.13, .62, .72], [1, 1, 1]]])
    data['coeff'][..., 0, :] = [4, -.5, .75]
    data['probe_valid'][1, 0, 0] = False
    data['occlusion'][:] = np.arange(8).reshape(2, 2, 2) / 8
    check(data, [4, -.5, .75])


def test_linear_field_cell_crossing(dtype):
    data = scene(dtype, [[[-3, 2, 5], [-1.25, 2.25, 8], [-1, 2.25, 8], [-.75, 2.25, 8],
                          [2.5, 2.75, 12], [3, 3, 17]]], (4, 3, 4))
    data['origin'][:] = [-3, 2, 5]
    data['spacing'][:] = [2, .5, 4]
    east, north, up = np.indices((4, 3, 4))
    data['coeff'][..., 0, :] = np.stack((2 * east - 3, north / 2 + 2, 4 * up + 5), axis=-1)
    check(data, data['position'].copy())


def test_axis_swap_negative(dtype):
    data = scene(dtype, [[.25, .5, .75]])
    data['coeff'][..., 0, :] = np.indices((2, 2, 2)).transpose(1, 2, 3, 0)
    check(data, [.25, .5, .75])
    data['coeff'] = data['coeff'].swapaxes(0, 2)
    check(data, [.75, .5, .25])


@pytest.mark.parametrize('corner,numerator', list(enumerate([3, 21, 3, 21, 1, 7, 1, 7])))
def test_corner_impulse(dtype, corner, numerator):
    data = scene(dtype, [[.25, .5, .875]])
    data['coeff'].reshape(8, 4, 3)[corner, 0] = [64, 128, -32]
    check(data, [numerator, 2 * numerator, -numerator / 2])


def test_direction_basis(dtype):
    data = scene(dtype, np.full((1, 5, 3), .5))
    data['normal'][:] = [[5, 0, 0], [0, -2, 0], [0, 0, 3], [-2, 3, 6], [2, -3, -6]]
    data['coeff'][:] = [[1, 2, 3], [7, 0, 14], [0, 7, 0], [7, 0, -7]]
    check(data, [[[8, 2, 17], [1, -5, 3], [8, 2, -4], [5, 5, -7], [-3, -1, 13]]])


def test_occlusion_and_direction(dtype):
    """Surviving weights are 3/8 and (1/8)*(1/2), hence a 6:1 mix."""
    data = scene(dtype, [[.25, .5, 0]])
    data['coeff'][:] = np.nan
    data['coeff'][0, 0, 0] = [[1, 2, 3], [0, 0, 0], [0, 0, 0], [4, 0, 0]]
    data['coeff'][1, 1, 0] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 5]]
    data['probe_valid'][0, 1, 0] = False
    data['occlusion'][1, 0, 0] = 1
    data['occlusion'][1, 1, 0] = .5
    check(data, [30 / 7, 13 / 7, 23 / 7])


def test_empty_support_and_black(dtype):
    data = scene(dtype, [[0, 0, 0], [.5, .5, .5]])
    data['coeff'][..., 0, :] = 8
    data['probe_valid'][:] = False
    check(data, 0, False)
    data['probe_valid'][:] = True
    data['occlusion'][:] = 1
    check(data, 0, False)
    data['occlusion'][1, 1, 1] = 0
    data['coeff'][1, 1, 1] = 0
    check(data, 0, [False, True])


def test_invalid_queries(dtype):
    data = scene(dtype, [[-.01, 0, 0], [0, 1.01, 0], [0, 0, 2], [np.nan, 0, 0], [np.inf, 0, 0],
                         [0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 1]])
    data['normal'][5] = 0
    data['normal'][6, 1] = np.nan
    data['valid'][7] = False
    data['coeff'][..., 0, :] = [1, 2, 3]
    check(data, [[0, 0, 0]] * 8 + [[1, 2, 3]], [False] * 8 + [True])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dynamic_environments(dtype, count):
    data = scene(dtype, np.zeros((count, 2, 2, 3)), (count, 3, 1, 1))
    label = np.arange(count, dtype=dtype)
    data['coeff'][..., 0, 0] = label[:, None, None, None]
    data['coeff'][..., 0, 1] = np.array([0, 1, 4], dtype)[:, None, None]
    data['coeff'][..., 3, 2] = 2
    data['position'][..., 0] = [[.25, .75], [1.25, 1.75]]
    expected = np.empty_like(data['position'])
    expected[..., 0] = label[:, None, None]
    expected[..., 1] = [[.25, .75], [1.75, 3.25]]
    expected[..., 2] = 2
    check(data, expected)
    data['position'][..., 0] = [[1.5, 2], [0, .5]]
    data['normal'] *= -3
    data['coeff'][..., 0, 0] = label[::-1, None, None, None]
    data['probe_valid'][::3, 1] = False
    data['occlusion'][1::3, 2] = 1
    expected[..., 0] = label[::-1, None, None]
    expected[..., 1] = [[2.5, 4], [0, .5]]
    expected[::3, ..., 1] = [[4, 4], [0, 0]]
    expected[1::3, 0, 0, 1] = 1
    expected[..., 2] = -2
    mask = np.ones_like(data['valid'])
    mask[1::3, 0, 1] = False
    expected[~mask] = 0
    check(data, expected, mask)
