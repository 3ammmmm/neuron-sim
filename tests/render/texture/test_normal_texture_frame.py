"""Float32 checks of both normal-map programs, the lowered trn2 program with fresh physical batches, and closed-form examples with an independent matrix solve for tangent frames."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.normal_texture_frame.reference import normal_texture_frame
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields


CASES = ('red', 'green', 'blue', 'mirror_u', 'mirror_v', 'backface', 'winding', 'scale', 'disabled',
         'mixed', 'zero_sample', 'zero_normal', 'bad_normal', 'bad_rgb', 'bad_uv', 'bad_vertex',
         'collapsed', 'singular', 'edge_on', 'uv_threshold', 'area_threshold', 'subnormal')


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.render.texture.normal_texture_frame import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    folder = tmp_path_factory.mktemp('normal_frame')
    compiler = compiled_support.namespace()
    inputs = rotated(7, 29)
    rows, data = device.bind(**inputs)
    program = device.build(rows)
    initial, = program.batches(data)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, output = compiler['compile_trn2'](program.function, *initial, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert stats['instructions']['DMA'] == len(program.reads) + len(program.writes)
    assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
    check_tiles(inputs, program, data, [output])

    work = folder / 'sg00'
    lowered, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    command = [driver, '-i', lowered, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
               '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={(work / "act_info.json").resolve(strict=True)}']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*args):
        for name, array in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    for actual, original in zip(replay(*initial), output, strict=True):
        np.testing.assert_array_equal(actual, original, strict=True)
    return program, replay


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_frames(compiled, case):
    verify_example(case, *compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129, 2049])
def test_compiled_rebind(compiled, nenv):
    verify_frames(nenv, *compiled)


@pytest.mark.compiled
def test_compiled_bindings(compiled):
    verify_bindings(*compiled)


def example(case):
    inputs = scene(np.float32, (7, 4))
    inputs['enabled'] = np.ones((7, 4), bool)
    verts, uv, normal, rgb = (inputs[name] for name in ('tri_vert', 'tri_uv', 'normal', 'texture_rgb'))
    slot = (np.arange(7), np.arange(7) % 4)
    if case in ('red', 'green', 'blue'):
        rgb[:] = 0.5
        rgb[..., ('red', 'green', 'blue').index(case)] = 1
    elif case in ('mirror_u', 'mirror_v'):
        uv[:, 1::2, :, int(case == 'mirror_v')] *= -1
    elif case == 'backface':
        normal[:, 1::2] *= -1
    elif case == 'winding':
        verts[:, 1::2] = verts[:, 1::2, ::-1]
        uv[:, 1::2] = uv[:, 1::2, ::-1]
    elif case == 'scale':
        scales = np.array([1e-30, 1e-12, 1e12, 1e30], np.float32)[None, :, None, None]
        verts *= scales
        uv /= scales
    elif case == 'disabled':
        inputs['enabled'] = False
        normal[:, 1::2] = [0, 3, 4]
    elif case == 'subnormal':
        verts[:, 0] *= 2.**-140
        uv[:, 1] *= 2.**-140
        normal[:, 2] *= 2.**-140
    elif case == 'mixed':
        for index, name in enumerate(('valid', 'sampled', 'enabled')):
            inputs[name][np.arange(7), (np.arange(7) + index) % 4] = False
    elif case == 'zero_sample':
        rgb[slot] = 0.5
    elif case == 'zero_normal':
        normal[slot] = 0
    elif case.startswith('bad_'):
        field = {'bad_normal': normal, 'bad_rgb': rgb, 'bad_uv': uv, 'bad_vertex': verts}[case]
        field[::2, 1, ..., 0] = np.nan
        field[2, 2, ..., 1] = np.inf
        field[6, 3, ..., 0] = -np.inf
    elif case == 'collapsed':
        verts[slot] = [[0, 0, 0], [1, 2, 3], [-2, -4, -6]]
        verts[:, 3] = 0
    elif case == 'singular':
        uv[slot] = [[1, 1], [2, 3], [3, 5]]
        uv[:, 3] = 0
    elif case == 'edge_on':
        normal[slot] = [1, 0, 0]
    elif case in ('uv_threshold', 'area_threshold'):
        target = uv if case == 'uv_threshold' else verts
        target[:, :, 1, 0] = target[:, :, 2, 0] = 1
        target[:, :, 2, 1] = np.finfo(np.float32).eps * np.array([0, 0.5, 1, 2])
    else:
        raise ValueError(case)
    return inputs


def rotated(nenv, seed):
    rng = np.random.default_rng(seed)
    inputs = scene(np.float32, (nenv, 4))
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 1, 3, 3)))
    inputs['tri_vert'][:] = inputs['tri_vert'] @ rotation + rng.normal(size=(nenv, 1, 1, 3))
    inputs['normal'][:] = [0.2, -0.3, 1.4] @ rotation
    inputs['tri_uv'][:] = [[0.1, 0.2], [1.4, -0.3], [0.6, 0.9]]
    inputs['tri_uv'][:, 1::2, :, seed % 2] *= -1
    inputs['texture_rgb'][:] = rng.random((nenv, 4, 3))
    return inputs


def check(inputs, program, launch):
    from neuron_sim.render.texture.normal_texture_frame import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    rows, data = device.bind(**inputs)
    assert program.shapes[0] == (128, program.G, rows, 9)
    assert 0 < program.sbuf_peak <= CAPACITY
    batches = [launch(*args) for args in program.batches(data)]
    return check_tiles(inputs, program, data, batches)


def check_tiles(inputs, program, data, batches):
    rows = program.shapes[0][2]
    count = 128 * program.G
    assert len(batches) == (data.nenv + count - 1) // count
    expected = normal_texture_frame(**inputs)
    axis_normal = np.where(expected.applied[..., None], data.normal, 0)
    hand = np.sign((np.cross(expected.tangent, expected.bitangent) * axis_normal).sum(axis=-1))
    bad = np.zeros(data.nenv, bool)
    for value in (data.normal, data.texture_rgb, data.tri_vert, data.tri_uv):
        bad |= ~np.isfinite(value).reshape(data.nenv, -1).all(axis=1)
    targets = (*expected[:3], expected.applied.astype(np.int32), hand.astype(np.int32), bad.astype(np.int32))
    actual = []
    for name, parts, target in zip(program.writes, zip(*batches, strict=True), targets, strict=True):
        for part in parts:
            assert part.dtype == target.dtype
            assert part.shape == (128, program.G, 1 if name == 'bad_env' else rows, 3 if target.ndim == 3 else 1)
        value = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        actual.append(value)
        if target.dtype == np.int32:
            np.testing.assert_array_equal(value, target, strict=True, err_msg=name)
            continue
        np.testing.assert_array_equal(value[~expected.applied], target[~expected.applied], strict=True, err_msg=name)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite], strict=True)
        difference = np.zeros_like(target, dtype=np.float64)
        difference[finite] = abs(value[finite].astype(np.float64) - target[finite])
        ratio = difference / (1 + abs(np.where(finite, target, 0).astype(np.float64)))
        env, surface, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = (f'{name} nenv={data.nenv} ratio={ratio.max():.10g} env={env} surface={surface} '
                   f'axis={axis} max_abs={difference.max():.10g}')
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary
    return actual


def verify_example(case, program, launch):
    tangent, bitangent, world, applied, hand, _ = check(example(case), program, launch)
    if case in ('red', 'green', 'blue'):
        np.testing.assert_array_equal(world, np.broadcast_to(np.eye(3)[('red', 'green', 'blue').index(case)],
                                                             world.shape))
    if case in ('mirror_u', 'mirror_v', 'backface'):
        np.testing.assert_array_equal(hand, np.tile([1, -1, 1, -1], (7, 1)))
        assert np.all(np.cross(tangent, bitangent)[..., 2] != 0)
    if case.endswith('_threshold'):
        np.testing.assert_array_equal(applied, np.tile([0, 0, 0, 1], (7, 1)))


def verify_frames(nenv, program, launch):
    first = rotated(nenv, 129)
    before = check(first, program, launch)
    second = rotated(nenv, 130)
    for name in first:
        first[name][-1] = second[name][-1]
    after = check(first, program, launch)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
    assert np.all(before[3] == 1)
    assert np.all(before[4][:, ::2] == -before[4][:, 1::2])
    assert not np.array_equal(before[2][-1], after[2][-1])


def verify_bindings(program, launch):
    inputs = example('red')
    previous = check(inputs, program, launch)
    for name, value in [('tri_vert', [[0, 0, 0], [1, 1, 0], [0, 1, 0]]),
                        ('tri_uv', [[0, 0], [-1, 0], [0, 1]]), ('normal', [1, 0, 1]),
                        ('texture_rgb', [0.5, 1, 0.5])]:
        inputs[name][-1, 2] = value
        current = check(inputs, program, launch)
        assert not np.array_equal(current[2][-1, 2], previous[2][-1, 2])
        for old, new in zip(previous[:5], current[:5], strict=True):
            np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
            np.testing.assert_array_equal(old[-1, [0, 1, 3]], new[-1, [0, 1, 3]], strict=True)
        previous = current


@pytest.mark.simulator
def test_bindings():
    from neuron_sim.render.texture.normal_texture_frame import kernel as device

    program = device.build(4)
    verify_bindings(program, program.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_frames(case):
    from neuron_sim.render.texture.normal_texture_frame import kernel as device

    program = device.build(4)
    verify_example(case, program, program.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129, 2049])
def test_rebind(nenv):
    from neuron_sim.render.texture.normal_texture_frame import kernel as device

    program = device.build(4)
    verify_frames(nenv, program, program.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(1,), (7, 2, 2)])
def test_public_interface(shape):
    from neuron_sim.render.texture.normal_texture_frame import kernel as device

    inputs = scene(np.float32, shape)
    inputs['enabled'] = False
    for actual, target in zip(device.normal_texture_frame(**inputs), normal_texture_frame(**inputs), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,)):
    def batch(value):
        return np.broadcast_to(np.asarray(value, dtype), shape + np.shape(value)).copy()

    return dict(tri_vert=batch([[0, 0, 0], [4, 0, 0], [1, 0.25, 0]]),
                tri_uv=batch([[0, 0], [1, 0], [0, 1]]), normal=batch([0, 0, 3]),
                valid=np.ones(shape, bool), texture_rgb=batch([0.75, 1, 0.25]),
                sampled=np.ones(shape, bool))


def unit(vector):
    return vector / np.linalg.norm(vector)


def reference(vertices, uv, normal, rgb):
    vertices, uv, normal, rgb = (value.astype(np.float64) for value in (vertices, uv, normal, rgb))
    derivative = np.linalg.solve(np.column_stack((uv, np.ones(3))), vertices)[:2]
    axis = unit(normal)
    projected = (np.eye(3) - np.outer(axis, axis)) @ derivative.T
    tangent = unit(projected[:, 0])
    bitangent = unit(projected[:, 1] - tangent * (tangent @ projected[:, 1]))
    basis = np.column_stack((tangent, bitangent, axis))
    return np.stack((tangent, bitangent, unit(basis @ (2 * rgb - 1))))


def reference_check(inputs, expected, applied):
    before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = normal_texture_frame(**inputs)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value, strict=True)
    dtype = inputs['normal'].dtype
    for vector in result[:3]:
        assert vector.dtype == dtype
    np.testing.assert_array_equal(result.applied, np.asarray(applied, bool), strict=True)
    assert_fields({'raster_normal': np.stack(result[:3], axis=-2)},
                  {'raster_normal': np.asarray(expected, np.float64)}, 'raster', dtype=dtype)


@pytest.mark.parametrize('rgb, expected', [
    ([0.5, 0.5, 1], [0, 0, 1]),
    ([1, 0.5, 0.5], [1, 0, 0]),
    ([0.5, 1, 0.5], [0, 1, 0]),
    ([0.875, 0.5, 1], [0.6, 0, 0.8]),
    ([0, 0, 0], unit(np.array([-1., -1., -1.]))),
])
def test_decode(dtype, rgb, expected):
    inputs = scene(dtype)
    inputs['texture_rgb'][:] = rgb
    reference_check(inputs, [[[1, 0, 0], [0, 1, 0], expected]], [True])


@pytest.mark.parametrize('mirror', [0, 1])
def test_mirrored_uv(dtype, mirror):
    inputs = scene(dtype)
    inputs['tri_uv'][..., mirror] = 1 - inputs['tri_uv'][..., mirror]
    inputs['texture_rgb'][:] = [0.875, 1, 0.5]
    sign = -1 if mirror == 0 else 1
    reference_check(inputs, [[[sign, 0, 0], [0, -sign, 0], [0.6 * sign, -0.8 * sign, 0]]], [True])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_matrix_reference_and_next_frame(dtype, nenv):
    inputs = scene(dtype, (nenv, 2))
    rng = np.random.default_rng(29)
    rotations, _ = np.linalg.qr(rng.normal(size=(nenv, 1, 3, 3)))
    inputs['tri_vert'][:] = inputs['tri_vert'] @ rotations + rng.normal(size=(nenv, 1, 1, 3))
    inputs['normal'][:] = np.array([0.2, -0.3, 1.4]) @ rotations
    inputs['normal'][:, 1] *= -1
    inputs['tri_uv'][:] = [[0.1, 0.2], [1.4, -0.3], [0.6, 0.9]]
    for _ in range(2):
        inputs['tri_uv'][:, 1, :, 1] *= -1
        inputs['texture_rgb'][:] = rng.random((nenv, 2, 3))
        expected = np.empty((nenv, 2, 3, 3))
        fields = ('tri_vert', 'tri_uv', 'normal', 'texture_rgb')
        for index in np.ndindex(nenv, 2):
            expected[index] = reference(*(inputs[key][index] for key in fields))
        reference_check(inputs, expected, np.ones((nenv, 2), bool))


def test_reversed_winding_and_scale(dtype):
    inputs = scene(dtype, (3,))
    scale = np.array([1e-12, 1, 1e12], dtype)[:, None, None]
    inputs['tri_vert'] = inputs['tri_vert'][:, [0, 2, 1]] * scale
    inputs['tri_uv'] = inputs['tri_uv'][:, [0, 2, 1]] / scale
    inputs['texture_rgb'][:] = [0.5, 1, 0.5]
    reference_check(inputs, [[[1, 0, 0], [0, 1, 0], [0, 1, 0]]] * 3, [True] * 3)


@pytest.mark.parametrize('key, value', [
    ('enabled', False), ('sampled', False), ('texture_rgb', [0.5, 0.5, 0.5]),
    ('texture_rgb', [np.nan, 1, 1]), ('tri_uv', np.inf), ('tri_vert', np.nan),
    ('tri_uv', [[1, 1], [2, 3], [3, 5]]), ('tri_uv', 0),
    ('tri_vert', [[0, 0, 0], [1, 2, 3], [-2, -4, -6]]), ('tri_vert', 0),
])
def test_fallback(dtype, key, value):
    inputs = scene(dtype)
    if key == 'enabled':
        inputs[key] = value
    else:
        inputs[key][:] = value
    reference_check(inputs, [[[0, 0, 0], [0, 0, 0], [0, 0, 1]]], [False])


def test_unusable_surface_or_projection(dtype):
    inputs = scene(dtype, (5,))
    inputs['valid'][0] = False
    inputs['normal'][1:] = [[0, 0, 0], [0, np.inf, 0], [1, 0, 0], [0, 1, 0]]
    expected = np.zeros((5, 3, 3))
    expected[3:, 2] = [[1, 0, 0], [0, 1, 0]]
    reference_check(inputs, expected, [False] * 5)


def test_mip_samples_and_mixed_masks(dtype):
    inputs = scene(dtype, (1, 4))
    inputs['enabled'] = np.array([[True, True, False, True]])
    inputs['valid'][0, 3] = False
    inputs['texture_rgb'], inputs['sampled'] = sample_texture_mip(
        [[(1, 1)]], [[np.array([[[0.5, 1, 0.5]]], dtype)]], np.array([[0, -1, 0, 0]]),
        np.zeros((1, 4, 2), dtype), np.zeros((1, 4), dtype), inputs['valid'])
    expected = np.zeros((1, 4, 3, 3))
    expected[0, 0] = [[1, 0, 0], [0, 1, 0], [0, 1, 0]]
    expected[0, 1:3, 2, 2] = 1
    reference_check(inputs, expected, [[True, False, False, False]])
