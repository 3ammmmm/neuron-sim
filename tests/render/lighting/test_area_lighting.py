"""Scalar quadrature and closed-form checks for rectangular lights.

Compare every port on NKI and on a replayed trn2 program.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.render.lighting.area_lighting.reference import AreaLighting, area_lighting
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,), count=1, pattern=((0, 0),)):
    lights = (shape[0], count)

    def vector(value, prefix=shape):
        return np.broadcast_to(np.array(value, dtype), (*prefix, 3)).copy()

    return dict(
        pnt=vector([0, 0, 0]), normal=vector([0, 0, 3]), view=vector([0, 0, 2]), valid=np.ones(shape, bool),
        base_rgb=vector([0.5, 0.25, 1]), mat_specular=np.full(shape, 0.25, dtype),
        mat_shininess=np.full(shape, 0.03125, dtype), light_xpos=vector([0, 0, 2], lights),
        light_u=vector([2, 0, 0], lights), light_v=vector([0, -1, 0], lights),
        light_diffuse=vector([1, 2, 1], (count,)), light_specular=vector([2, 0, 1], (count,)),
        light_valid=np.ones(lights, bool), pattern=np.asarray(pattern, dtype).reshape(-1, 2),
        visibility=np.ones((*shape, count, len(pattern)), dtype),
    )


def unit(vector):
    length = math.hypot(*vector)
    return [component / length for component in vector] if length else [0.] * 3


def integrate(data):
    shape = data['valid'].shape
    lights = data['light_valid'].shape
    samples = len(data['pattern'])
    rays = (*shape, lights[1], samples)
    positions = np.zeros((*lights, samples, 3))
    weights = np.zeros((*lights, samples))
    directions = np.zeros((*rays, 3))
    receiver, source, falloff = (np.zeros(rays) for _ in range(3))
    direct = np.zeros((*shape, lights[1], 3))
    total = np.zeros((*shape, 3))
    for index in np.ndindex(shape):
        point = data['pnt'][index].tolist()
        normal = unit(data['normal'][index].tolist())
        eye = unit(data['view'][index].tolist())
        for lamp in range(lights[1]):
            pose = (index[0], lamp)
            if not data['light_valid'][pose]:
                continue
            center, axis_u, axis_v = (data[name][pose].tolist() for name in ('light_xpos', 'light_u', 'light_v'))
            cross = [axis_u[first] * axis_v[second] - axis_v[first] * axis_u[second]
                     for first, second in ((1, 2), (2, 0), (0, 1))]
            for sample, (offset_u, offset_v) in enumerate(data['pattern'].tolist()):
                key = (*index, lamp, sample)
                position = [center[dim] + offset_u * axis_u[dim] + offset_v * axis_v[dim] for dim in range(3)]
                positions[pose][sample] = position
                area = 4 * math.hypot(*cross) / samples
                weights[pose][sample] = area
                delta = [position[dim] - point[dim] for dim in range(3)]
                squared = math.sumprod(delta, delta)
                if not data['valid'][index] or not area or not squared:
                    continue
                ray = unit(delta)
                directions[key] = ray
                receiver[key] = max(0., math.sumprod(normal, ray))
                source[key] = max(0., -math.sumprod(unit(cross), ray))
                falloff[key] = 1 / squared
                half = unit([eye[dim] + ray[dim] for dim in range(3)])
                glossy = 0.
                if any(eye) and any(half):
                    power = 128 * float(data['mat_shininess'][index])
                    glossy = float(data['mat_specular'][index]) * max(0., math.sumprod(normal, half))**power
                solid_angle = area * source[key] / squared * float(data['visibility'][key])
                for channel in range(3):
                    diffuse = float(data['base_rgb'][index][channel]) * float(data['light_diffuse'][lamp, channel])
                    response = diffuse + glossy * float(data['light_specular'][lamp, channel])
                    value = solid_angle * receiver[key] * response
                    direct[index][lamp, channel] += value
                    total[index][channel] += value
    return positions, weights, directions, receiver, source, falloff, direct, total


def reference_check(data):
    result = area_lighting(**data)
    dtype = data['pnt'].dtype
    maximum = 0.
    for actual, expected in zip(result, integrate(data), strict=True):
        assert actual.dtype == dtype and actual.shape == expected.shape
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[expected == 0], 0)
        ratio = abs(actual - expected) / ((1 + abs(expected)) * 16 * np.finfo(dtype).eps)
        assert np.all(ratio <= 1), ratio.max()
        maximum = max(maximum, ratio.max(initial=0))
    return result


def test_center_area_distance_and_gloss(dtype):
    result = reference_check(scene(dtype))
    np.testing.assert_array_equal(result.area_weight, [[[8]]])
    np.testing.assert_array_equal(result.attenuation, [[[0.25]]])
    np.testing.assert_array_equal(result.rgb, [[2, 1, 2.5]])


def test_oblique_emitter(dtype):
    data = scene(dtype)
    data['light_u'][:] = [1.5, 0, 2]
    data['mat_specular'][:] = 0
    result = reference_check(data)
    np.testing.assert_array_equal(result.rgb, [[0.75, 0.75, 1.5]])


@pytest.mark.parametrize('field', ['light_v', 'normal', 'light_u', 'light_xpos', 'visibility', 'valid',
                                   'light_valid', 'light_diffuse'])
def test_zero_contribution(dtype, field):
    data = scene(dtype)
    if field in ('light_v', 'normal'):
        data[field] *= -1
    else:
        data[field][:] = 0
    if field == 'light_diffuse':
        data['light_specular'][:] = 0
    result = reference_check(data)
    np.testing.assert_array_equal(result.per_light, 0)
    np.testing.assert_array_equal(result.rgb, 0)


@pytest.mark.parametrize('view', [[0, 0, 0], [0, 0, -1]])
def test_no_halfway_highlight(dtype, view):
    data = scene(dtype)
    data['view'][:] = view
    data['mat_shininess'][:] = 0
    np.testing.assert_array_equal(reference_check(data).rgb, [[1, 1, 2]])


def test_partial_visibility(dtype):
    data = scene(dtype, (1, 3), pattern=[(0, 0), (1, -1), (-0.25, 0.75)])
    data['visibility'][0, :, 0] = [[1, 0, 0], [0, 1, 0], [0.25, 0.75, 0]]
    result = reference_check(data)
    assert np.all(result.rgb[0, 0] > result.rgb[0, 2])
    assert np.all(result.rgb[0, 2] > result.rgb[0, 1])


def test_boolean_occlusion_and_tilted_receiver(dtype):
    data = scene(dtype, pattern=[(0, 0), (1, 1)])
    data['normal'][:] = [4, 0, 3]
    data['mat_specular'][:] = 0
    data['visibility'] = np.array([[[True, False]]])
    np.testing.assert_array_equal(reference_check(data).rgb, np.array([[0.3, 0.3, 0.6]], dtype))


@pytest.mark.parametrize('count,pattern', [(0, [(0, 0)]), (2, [])])
def test_empty_integral(dtype, count, pattern):
    np.testing.assert_array_equal(reference_check(scene(dtype, (7, 2), count, pattern)).rgb, 0)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_rotated_lights_and_reordering(dtype, environments):
    data = scene(dtype, (environments, 2, 2), 3, [(-0.75, 0.5), (0.25, -0.5), (0.5, 0.75), (0, 0)])
    rng = np.random.default_rng(501)
    for name in ('pnt', 'view', 'normal', 'light_xpos'):
        data[name] += rng.uniform(-0.6, 0.6, data[name].shape).astype(dtype)
    for name in ('base_rgb', 'light_diffuse', 'light_specular', 'visibility', 'mat_specular'):
        data[name][:] = rng.random(data[name].shape)
    data['light_u'][:] = [[0, 1, 0], [0.5, 0, 0.75], [1.25, 0, 0]]
    data['light_v'][:] = [[2, 0, 0], [0, -1.5, 0], [0, -0.25, 0.5]]
    data['light_valid'][1::3, 1] = False
    data['valid'][::2, 1, 0] = False
    before = reference_check(data)
    order = [2, 0, 1]
    for name in ('light_xpos', 'light_u', 'light_v', 'light_valid'):
        data[name] = data[name][:, order]
    for name in ('light_diffuse', 'light_specular'):
        data[name] = data[name][order]
    data['visibility'] = data['visibility'][..., order, :]
    after = reference_check(data)
    np.testing.assert_array_equal(after.per_light, before.per_light[..., order, :])


def frame(nenv):
    args = scene(np.float32, (nenv, 2, 2, 2), 2, [(0, 0), (-.75, .5), (.25, -.5)])
    args['light_xpos'][:] = [[.25, 0, 3], [1, -.25, 2.5]]
    args['light_u'][:] = [[.75, 0, .5], [.5, 0, 0]]
    args['light_v'][:] = [[0, -.5, 0], [0, -.75, .25]]
    args['light_diffuse'][:] = [[1, .125, 0], [0, .25, 1]]
    args['light_specular'][:] = [[.5, .25, .1], [.1, .75, .5]]
    args['view'][:, 1] = [.5, .25, 1]
    args['pnt'][:, :, 1, :, 0] = .5
    args['normal'][:, :, :, 1] = [-.25, .5, 1]
    args['light_xpos'][:, 0, 1] += np.arange(nenv, dtype=np.float32) / 256
    args['mat_shininess'][:, 1] = .075
    return args


def kernel_check(actual, args):
    expected = area_lighting(**args)
    ratios = {}
    worst = (0., 0, 0.)
    for name, value, reference in zip(AreaLighting._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        assert np.isfinite(value).all(), name
        np.testing.assert_array_equal(value[reference == 0], 0, err_msg=name)
        error = np.abs(value.astype(np.float64) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64)))
        ratio = error / bound
        ratios[name] = float(ratio.max(initial=0))
        if ratios[name] > worst[0]:
            worst = (ratios[name], int(np.unravel_index(ratio.argmax(), ratio.shape)[0]), float(error.max()))
        assert ratios[name] <= 1, (name, ratios[name])
    return actual


def simulate(args):
    from neuron_sim.render.lighting.area_lighting import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = kernel.bind(**args)
    with _testing.simulator_only():
        result = launcher.run_segment(model, data, 'area_lighting', device='sim')
    assert launcher.last_run()['execution'] == 'simulator'
    return kernel_check(AreaLighting(*(getattr(result, name) for name in kernel.BINDING.writes)), args)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.area_lighting import kernel

    folder = tmp_path_factory.mktemp('area_lighting')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    initial = frame(7)
    model, data = kernel.bind(**initial)
    leaf = kernel.build(model)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(leaf.function, *next(leaf.batches(data)), artifacts_dir=str(folder),
                                   simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] == leaf.instructions['DMA']

    def unpack(bound, batches):
        assert len(batches) == (bound.nenv + 127) // 128
        values = []
        for name, parts in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            assert all(part.shape[:2] == (128, 1) for part in parts)
            values.append(np.concatenate(parts)[:bound.nenv].reshape(getattr(bound, name).shape))
        return AreaLighting(*values)

    kernel_check(unpack(data, [first]), initial)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]

    def replay(batch):
        for name, port in zip(leaf.input_names, batch, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    def run(args):
        spec, bound = kernel.bind(**args)
        assert spec.sizes == model.sizes
        return kernel_check(unpack(bound, [replay(batch) for batch in leaf.batches(bound)]), args)

    return run


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request):
    return simulate if request.param == 'level1' else request.getfixturevalue('compiled')


def test_oblique_two_colors_and_cameras(run):
    result = run(frame(1))
    red, blue = result.per_light[0, 0, 0, 0]
    assert red[0] > red[2] and blue[2] > blue[0]
    assert np.any(result.rgb[:, 0] != result.rgb[:, 1])
    assert np.all(result.emitter_cos > 0)


def test_runtime_pose(run):
    args = frame(7)
    before = run(args)
    args['light_xpos'][:, 0, 2] += 1
    args['light_u'][:, 0] = [1, 0, -.25]
    after = run(args)
    assert np.any(after.sample_pos != before.sample_pos)
    assert np.any(after.per_light[..., 0, :] != before.per_light[..., 0, :])
    np.testing.assert_array_equal(after.per_light[..., 1, :], before.per_light[..., 1, :])


def test_visibility_switch(run):
    args = frame(7)
    args['visibility'][..., 0, :] = [0, .375, 1]
    partial = run(args)
    args['visibility'] = args['visibility'] == 1
    args['visibility'][..., 0, :] = False
    blocked = run(args)
    np.testing.assert_array_equal(blocked.per_light[..., 0, :], 0)
    np.testing.assert_array_equal(blocked.area_weight, partial.area_weight)
    assert np.all(partial.rgb > blocked.rgb)


def test_back_faces_and_switches(run):
    args = frame(7)
    args['light_v'][:, 0] *= -1
    args['normal'][:, 1] *= -1
    args['light_valid'][::2, 1] = False
    args['valid'][1::2, 0, 0] = False
    result = run(args)
    np.testing.assert_array_equal(result.per_light[..., 0, :], 0)
    np.testing.assert_array_equal(result.rgb[:, 1], 0)
    np.testing.assert_array_equal(result.rgb[::2], 0)
    assert result.rgb[1::2].any()


def test_degenerate_and_coincident(run):
    args = frame(1)
    args['light_u'][:, 0] = 0
    args['pnt'][0, 0, 0, 0] = args['light_xpos'][0, 1]
    result = run(args)
    np.testing.assert_array_equal(result.attenuation[..., 0, :], 0)
    assert result.attenuation[0, 0, 0, 0, 1, 0] == 0
    assert result.rgb.any()


def test_runtime_material_and_pattern(run):
    args = frame(7)
    args['base_rgb'][:] = 0
    args['view'][:, 0] = 0
    glossy = run(args)
    assert glossy.rgb[:, 1].any()
    np.testing.assert_array_equal(glossy.rgb[:, 0], 0)
    args['mat_specular'][:] = 0
    np.testing.assert_array_equal(run(args).rgb, 0)
    args['base_rgb'][:] = [.5, 1, .125]
    args['pattern'][1] = [1, 1]
    args['light_diffuse'][1] = [1, 1, 0]
    matte = run(args)
    assert np.any(matte.sample_pos != glossy.sample_pos)
    assert matte.rgb[:, 0].any()


def test_tail_129(run):
    args = frame(129)
    args['visibility'][128, 1] = 0
    args['light_valid'][128, 0] = False
    result = run(args)
    np.testing.assert_array_equal(result.rgb[128, 1], 0)
    assert result.rgb[128, 0].any() and result.rgb[0, 1].any()


def test_center_gloss_and_undefined_halfway(run):
    args = frame(1)
    args['light_xpos'][:, 0] = [0, 0, 2]
    args['light_u'][:, 0] = [1, 0, 0]
    args['light_v'][:, 0] = [0, -.75, 0]
    args['light_valid'] = [True, False]
    args['light_specular'][0] = [2, 1, .5]
    args['visibility'][...] = [1, 0, 0]
    args['base_rgb'][:] = 0
    args['pnt'][:] = 0
    args['normal'][:] = [0, 0, 1]
    args['view'][:, 1] = [0, 0, -1]
    args['mat_shininess'][:] = 0
    result = run(args)
    expected = np.array([.125, .0625, .03125], np.float64)
    bound = 16 * np.finfo(np.float32).eps * (1 + expected)
    assert np.all(np.abs(result.rgb[0, 0, 0, 0] - expected) <= bound)
    np.testing.assert_array_equal(result.rgb[0, 1], 0)


@pytest.mark.simulator
def test_level1_grouped_random_tail():
    from neuron_sim.render.lighting.area_lighting import kernel

    args = scene(np.float32, (2049,), 2, [(0, 0), (.5, -.5), (-.25, .75)])
    rng = np.random.default_rng(150)
    for name in ('pnt', 'normal', 'view', 'light_xpos'):
        args[name] += rng.uniform(-.4, .4, args[name].shape).astype(np.float32)
    for name in ('visibility', 'base_rgb', 'light_diffuse', 'light_specular', 'mat_specular'):
        args[name][:] = rng.random(args[name].shape)
    args['light_u'][:] = [[.75, 0, .5], [0, 1, 0]]
    args['light_v'][:] = [[0, -.5, 0], [1, 0, 0]]
    model, data = kernel.bind(**args)
    leaf = kernel.build(model, G=2)
    result = leaf.simulate(data)
    kernel_check(AreaLighting(*(getattr(result, name) for name in leaf.writes)), args)


@pytest.mark.simulator
@pytest.mark.parametrize('lights,pattern', [(0, [(0, 0)]), (2, [])])
def test_level1_empty(lights, pattern):
    from neuron_sim.render.lighting.area_lighting import kernel
    from tests.support import kernel_contract_checks as _testing

    args = scene(np.float32, (7,), lights, pattern)
    with _testing.simulator_only():
        result = kernel.area_lighting(**args)
    np.testing.assert_array_equal(kernel_check(result, args).rgb, 0)


@pytest.mark.simulator
def test_level1_reversed_cross_detected(monkeypatch):
    from neuron_sim.render.lighting.area_lighting import kernel

    cross = kernel.emit_cross
    monkeypatch.setattr(kernel, 'emit_cross', lambda cx, left, right: cross(cx, right, left))
    with pytest.raises(AssertionError, match='emitter_cos'):
        simulate(frame(1))
