"""Compare all physical outputs of the kernel with the reference, including replay and tail lanes."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.core.two_sided_material.reference import MaterialSide, two_sided_material
from neuron_sim.render.export.mesh_tangent_frame.reference import mesh_tangent_frame
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def frame(count):
    data = scene(np.float32, (count, 2, 3))
    data['light_type'][3] = 0
    data['light_cutoff'] = np.full(4, 60, np.float32)
    data['light_exponent'] = np.full(4, 2.5, np.float32)
    data['light_xpos'][:, 3] = [1, 0, 2]
    data['light_diffuse'][3] = [.15, .25, .35]
    data['light_specular'][3] = [.1, .2, .3]
    data['view'][:, 1] *= -1
    data['handedness'][..., 1] = -1
    data['two_sided'][..., 2] = False
    data['valid'][::3, 0, 2] = False
    data['front'].base_rgb[..., 0] = (np.arange(count)[:, None, None] + 1) / (count + 1)
    return data


def compare(actual, expected):
    worst = 0.
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, err_msg=name)
        else:
            assert np.isfinite(value).all(), name
            np.testing.assert_array_equal(value[~expected.valid], 0, err_msg=name)
            error = abs(value.astype(float) - target) / ((1 + abs(target.astype(float))) * 16 * np.finfo('f').eps)
            index = np.unravel_index(error.argmax(), error.shape)
            assert error[index] <= 1, (name, index, value[index], target[index], error[index])
            worst = max(worst, error[index])
    np.testing.assert_array_equal(actual.tangent[~expected.applied], 0)
    np.testing.assert_array_equal(actual.bitangent[~expected.applied], 0)


def check_batch(outputs, expected, start):
    from neuron_sim.render.core.two_sided_material import kernel as material

    indices = np.arange(start, start + 128)
    indices[indices >= len(expected.valid)] = 0
    for value, target in zip(outputs, expected, strict=True):
        width = 1 if target.dtype == bool else 3
        assert value.shape == (128, 1, 6, width)
        if width == 1:
            assert value.dtype == np.int32
            np.testing.assert_array_equal(value, target[indices].reshape(value.shape))
        else:
            assert value.dtype == np.float32
    physical = material.TwoSidedMaterial(*(value.reshape(128, *target.shape[1:]).astype(target.dtype, copy=False)
                                          for value, target in zip(outputs, expected, strict=True)))
    compare(physical, type(expected)(*(field[indices] for field in expected)))


def compile_program(leaf, inputs, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.core.two_sided_material import kernel as material

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    ports = next(leaf.batches(material.pack(**inputs)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(leaf.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert leaf.sbuf_peak <= _conv.CAPACITY
    check_batch(outputs, two_sided_material(**inputs), 0)
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]

    def replay(*args):
        for name, value in zip(leaf.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=['nki', 'compiler'])
def shade(request, tmp_path_factory):
    from neuron_sim.render.core.two_sided_material import kernel as material

    inputs = frame(7)
    leaf = material.build(SimpleNamespace(**inputs), rows=6)
    launch = (leaf.simulate_batch if request.param == 'nki' else
              compile_program(leaf, inputs, tmp_path_factory.mktemp('material')))

    def run(data):
        expected = two_sided_material(**data)
        start = 0

        def checked_launch(*args):
            nonlocal start
            outputs = launch(*args)
            check_batch(outputs, expected, start)
            start += 128
            return outputs

        with patch.object(leaf, 'simulate_batch', checked_launch):
            actual = leaf.simulate(material.pack(**data))
        assert start == 128 * ((len(expected.valid) + 127) // 128)
        compare(actual, expected)
        return actual

    return run


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_continuous_flip(shade, count):
    data = frame(count)
    rng = np.random.default_rng(152)
    for key in ('position', 'normal', 'view', 'tangent', 'visibility', 'light_xpos'):
        value = data[key]
        value += rng.uniform(-.35, 0 if key == 'visibility' else .35, value.shape).astype(np.float32)
    first = shade(data)
    data['view'] *= -1
    data['back'].normal_rgb[:] = [.9, .6, .8]
    data['back'].mat_shininess[:] = .037
    data['visibility'][..., 0] = 0
    data['light_active'][3] = True
    data['light_diffuse'][1] *= .25
    second = shade(data)
    data['view'] *= -1
    data['light_xdir'][:, 0] *= -1
    third = shade(data)
    np.testing.assert_array_equal(first.back_facing, third.back_facing)
    assert np.all(first.back_facing[..., :2] != second.back_facing[..., :2])
    assert not np.array_equal(first.rgb, third.rgb)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('double', [True, False])
def test_backlight(shade, count, double):
    data = frame(count)
    data['two_sided'] = double
    data['front'].sampled[:] = False
    data['ambient'][:] = 0
    data['visibility'][:] = [0, .25, 0, 0]
    result = shade(data)
    np.testing.assert_array_equal(result.reflected[:, 0], 0)
    if double:
        np.testing.assert_array_equal(result.transmitted[0, 0, 0], np.array([.15, .15, .2], np.float32))
    else:
        np.testing.assert_array_equal(result.transmitted, 0)
        assert not result.valid[:, 1].any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('bad', ['missing', 'zero', 'nan', 'parallel', 'handedness', 'infinite'])
def test_frame_fallback(shade, bad):
    data = frame(7)
    if bad == 'missing':
        data['back'].sampled[:] = False
    elif bad in ('zero', 'nan'):
        data['back'].normal_rgb[:] = .5 if bad == 'zero' else np.nan
    elif bad == 'parallel':
        data['tangent'][:, 1] = [0, 0, -2]
    elif bad == 'handedness':
        data['handedness'][:, 1] = 0
    else:
        data['tangent'][:, 1] = np.inf
    result = shade(data)
    assert not result.applied[:, 1].any()
    np.testing.assert_array_equal(result.world_normal[:, 1, :2, 2], -1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_background(shade):
    data = frame(129)
    data['view'][::2, 0, 0] = np.nan
    data['normal'][::3, 1, 1] = np.inf
    data['view'][1::2, 1, 0] = 0
    data['normal'][1::2, 0, 1] = 0
    data['position'][~data['valid']] = np.nan
    data['front'].base_rgb[:, 1] = np.nan
    data['back'].base_rgb[:, 0] = np.nan
    data['visibility'] = np.zeros_like(data['visibility'], bool)
    data['light_diffuse'][3] = np.nan
    result = shade(data)
    np.testing.assert_array_equal(result.transmitted, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_grazing(shade):
    data = frame(128)
    data['view'][:] = [1, 0, .0001]
    data['view'][:, 1, :, 2] *= -1
    data['view'][0, 0, 0, 2] = 0
    cosine = data['view'][..., 2] / np.linalg.norm(data['view'], axis=-1)
    ties = np.count_nonzero(abs(cosine) < 16 * np.finfo('f').eps)
    assert ties == 1 and ties <= .01 * cosine.size
    result = shade(data)
    assert result.valid[0, 0, 0] and not result.back_facing[0, 0, 0]


@pytest.mark.simulator
@pytest.mark.compiled
def test_spot_and_attenuation(shade):
    data = frame(7)
    data['light_active'][:] = [False, False, True, True]
    data['light_xpos'][0, 2] = 0
    data['light_xdir'][::2, 3] *= -1
    data['light_attenuation'][3] = [1, .25, .5]
    data['light_attenuation'][2] = [-1, 0, 0]
    data['ambient'][:] = 0
    result = shade(data)
    np.testing.assert_array_equal(result.rgb[::2], 0)
    assert result.rgb[1::2].any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_zero_power_and_opposing_view(shade):
    data = frame(7)
    data['front'].mat_shininess[:] = 0
    data['back'].mat_shininess[:] = 0
    data['light_exponent'][3] = 0
    data['light_active'][3] = True
    data['view'][..., 2] *= 1e-25
    data['normal'] *= 1e25
    data['tangent'] *= 1e-25
    shade(data)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiler'])
def test_ambient_only(level, tmp_path):
    from neuron_sim.render.core.two_sided_material import kernel as material

    data = frame(1)
    for key, field in data.items():
        if key.startswith('light_'):
            data[key] = field[:, :0] if field.ndim == 3 else field[:0]
    data['visibility'] = data['visibility'][..., :0]
    if level == 'nki':
        compare(material.run(**data), two_sided_material(**data))
    else:
        compile_program(material.build(SimpleNamespace(**data), rows=6), data, tmp_path)


@pytest.mark.simulator
def test_nki_wrong_cross(monkeypatch):
    from neuron_sim.render.core.two_sided_material import kernel as material

    data = frame(7)
    cross = material.emit_cross
    monkeypatch.setattr(material, 'emit_cross', lambda ctx, left, right: cross(ctx, right, left))
    with pytest.raises(AssertionError, match='rgb'):
        compare(material.run(**data), two_sided_material(**data))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,)):
    def fill(value, prefix=shape):
        return np.broadcast_to(np.asarray(value, dtype), prefix + np.shape(value)).copy()

    def material(color, through, specular, power, sample):
        return MaterialSide(fill(color), fill(through), fill(specular), fill(power), fill(sample), np.ones(shape, bool))

    return dict(
        position=fill([0, 0, 0]), normal=fill([0, 0, 2]), tangent=fill([3, 0, 1]), handedness=fill(1),
        view=fill([0, 0, 3]), valid=np.ones(shape, bool), two_sided=np.ones(shape, bool),
        front=material([0.8, 0.4, 0.1], [0.2, 0.6, 0.4], 0.25, 1/32, [0.75, 0.25, 1]),
        back=material([0.1, 0.3, 0.9], [0.7, 0.1, 0.2], 0.5, 1/16, [0.25, 0.75, 1]),
        visibility=fill([1, 0.5, 0.8, 1]), ambient=np.array([0.1, 0.2, 0.3], dtype),
        light_type=np.array([1, 1, 2, 1]), light_active=np.array([True, True, True, False]),
        light_xpos=fill([[0, 0, 0], [0, 0, 0], [1, -1, 3], [0, 0, 0]], shape[:1]),
        light_xdir=fill([[0, 0, -1], [0, 0, 1], [0, 0, -1], [0, 0, -1]], shape[:1]),
        light_diffuse=np.array([[1, 2, 3], [3, 1, 2], [1, 1, 1], [8, 8, 8]], dtype),
        light_specular=np.array([[1, 1, 1], [1, 2, 1], [0.4, 0.2, 0.7], [9, 9, 9]], dtype),
        light_attenuation=np.array([[1, 0, 0], [1, 0, 0], [1, 0.2, 0.1], [1, 0, 0]], dtype),
    )


def unit(vector):
    return vector / np.linalg.norm(vector)


def pixel(data, index):
    def vector(name):
        return data[name][index].astype(float)

    normal, view = vector('normal'), vector('view')
    double = np.broadcast_to(data['two_sided'], data['valid'].shape)[index]
    if not data['valid'][index] or not np.isfinite([normal, view]).all() or not normal.any() or not view.any():
        return None
    reverse = normal @ view < 0
    if reverse and not double:
        return None
    side = data['back' if reverse else 'front']
    eye = unit(view)
    axis = unit(-normal if reverse else normal)
    tangent = bitangent = np.zeros(3)
    mapped = axis
    local = side.normal_rgb[index].astype(float) * 2 - 1
    sign = float(data['handedness'][index])
    projected = (np.eye(3) - np.outer(axis, axis)) @ vector('tangent')
    applied = (side.sampled[index] and np.isfinite(local).all() and local.any() and abs(sign) == 1
               and np.isfinite(projected).all() and projected.any())
    if applied:
        tangent = unit(projected)
        bitangent = sign * np.cross(axis, tangent)
        mapped = unit(np.column_stack((tangent, bitangent, axis)) @ local)

    color = side.base_rgb[index].astype(float)
    reflected = color * data['ambient']
    transmitted = np.zeros(3)
    for lamp, kind in enumerate(data['light_type']):
        if not data['light_active'][lamp]:
            continue
        weight = float(data['visibility'][index][lamp])
        pose = (index[0], lamp)
        if kind == 1:
            toward = -data['light_xdir'][pose].astype(float)
        else:
            offset = data['light_xpos'][pose].astype(float) - vector('position')
            distance = np.linalg.norm(offset)
            toward = unit(offset)
            weight /= data['light_attenuation'][lamp] @ [1, distance, distance**2]
        cosine = mapped @ toward
        diffuse = data['light_diffuse'][lamp].astype(float)
        if cosine > 0:
            reflected += weight * cosine * color * diffuse
            if (eye + toward).any():
                gloss = np.clip(unit(eye + toward) @ mapped, 0, 1) ** (128 * float(side.mat_shininess[index]))
                reflected += weight * gloss * float(side.mat_specular[index]) * data['light_specular'][lamp]
        elif double:
            transmitted -= weight * cosine * diffuse * side.transmission_rgb[index]
    return reflected + transmitted, reflected, transmitted, tangent, bitangent, mapped, applied, reverse, True


def check(data):
    result = two_sided_material(**data)
    shape = data['valid'].shape
    dtype = data['normal'].dtype
    expected = [np.zeros(shape + (3,)) for _ in range(6)] + [np.zeros(shape, bool) for _ in range(3)]
    for index in np.ndindex(shape):
        values = pixel(data, index)
        if values is not None:
            for field, value in zip(expected, values, strict=True):
                field[index] = value
    maximum = 0.0
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target, strict=True)
        else:
            assert actual.dtype == dtype
            np.testing.assert_array_equal(actual[~expected[-1]], 0)
            ratio = np.max(np.abs(actual - target) / ((1 + np.abs(target)) * 16 * np.finfo(dtype).eps))
            assert ratio <= 1, (name, ratio)
            maximum = max(maximum, ratio)
    return result


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('mirror', [-1, 1])
def test_winding_and_mirror(dtype, reverse, mirror):
    points = np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0]]], dtype)
    order = np.array([[0, 2, 1] if reverse else [0, 1, 2]])
    coords = np.array([[0, 0], [1, 0], [0, mirror]], dtype)[order]
    first, second = points[0, order[0, 1:]]
    normals = np.broadcast_to(np.cross(first, second), points.shape)
    frame = mesh_tangent_frame(points, normals, order, coords, order)
    data = scene(dtype, (1, 3))
    data.update(normal=normals, tangent=frame.tangent[:, 0], handedness=frame.handedness[:, 0],
                valid=frame.valid[:, 0])
    result = check(data)
    assert result.applied.all()
    np.testing.assert_array_equal(result.back_facing, reverse)
    np.testing.assert_array_equal(result.bitangent[..., 1], -mirror if reverse else mirror)


def test_back_frame(dtype):
    data = scene(dtype, (1, 2))
    data['view'][0, 1, 2] *= -1
    for side in (data['front'], data['back']):
        side.normal_rgb[:] = [0.5, 1, 0.5]
    result = check(data)
    np.testing.assert_array_equal(result.world_normal, [[[0, 1, 0], [0, -1, 0]]])


def test_grazing_and_culling(dtype):
    data = scene(dtype, (1, 128))
    data['view'][...] = [1, 0, 0.0001]
    data['view'][:, 1::2, 2] *= -1
    data['view'][0, 0, 2] = 0
    data['two_sided'][:, :64] = False
    result = check(data)
    assert result.valid.sum() == 96 and result.back_facing.sum() == 32
    np.testing.assert_array_equal(result.transmitted[:, :64], 0)
    cosine = data['view'][..., 2] / np.linalg.norm(data['view'], axis=-1)
    ties = np.count_nonzero(np.abs(cosine) < 16 * np.finfo(dtype).eps)
    assert ties == 1 and ties <= cosine.size * 0.01


def test_backlight_only(dtype):
    data = scene(dtype, (3,))
    data['ambient'][:] = 0
    data['front'].sampled[:] = False
    data['front'].transmission_rgb[:] = [0.5, 1, 0.25]
    data['visibility'][:] = 0
    data['visibility'][:, 1] = [1, 0.25, 0]
    result = check(data)
    np.testing.assert_array_equal(result.reflected, 0)
    np.testing.assert_array_equal(result.transmitted, [[1.5, 1, 0.5], [0.375, 0.25, 0.125], [0, 0, 0]])
    np.testing.assert_array_equal(result.rgb, result.transmitted)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_multiple_lights_and_frames(dtype, count):
    data = scene(dtype, (count, 2, 3))
    rng = np.random.default_rng(52)
    for name in ('position', 'normal', 'view', 'tangent', 'visibility', 'light_xpos'):
        field = data[name]
        field += rng.uniform(-0.4, 0 if name == 'visibility' else 0.4, field.shape).astype(dtype)
    data['view'][:, 1] *= -1
    data['handedness'][..., 1] = -1
    data['two_sided'][..., 2] = False
    data['valid'][::3, 0, 2] = False
    check(data)
    data['view'] *= -1
    data['back'].normal_rgb[:] = [0.9, 0.6, 0.8]
    data['visibility'][..., 0] = 0
    check(data)


def test_fallbacks(dtype):
    data = scene(dtype, (8,))
    data['view'] *= -1
    data['back'].sampled[0] = False
    data['back'].normal_rgb[1] = 0.5
    data['back'].normal_rgb[2] = np.nan
    data['tangent'][3] = [0, 0, 3]
    data['handedness'][4] = 0
    data['normal'][5] = 0
    data['view'][6] = 0
    data['normal'][7] = np.inf
    result = check(data)
    assert not result.applied.any()
    np.testing.assert_array_equal(result.world_normal[:5, 2], -1)
    np.testing.assert_array_equal(result.tangent, 0)
    np.testing.assert_array_equal(result.bitangent, 0)


def test_no_lights(dtype):
    data = scene(dtype)
    for name, field in data.items():
        if name.startswith('light_'):
            data[name] = field[:, :0] if field.ndim == 3 else field[:0]
    data.update(visibility=np.empty((1, 0), dtype), two_sided=False)
    result = check(data)
    np.testing.assert_array_equal(result.rgb, data['front'].base_rgb * data['ambient'])
    np.testing.assert_array_equal(result.transmitted, 0)
