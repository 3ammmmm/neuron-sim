"""Exercise one fixed projection program with changing cubemaps and surface batches, then independent spherical triangle quadrature and analytic lighting fields.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.render.lighting.environment_diffuse.reference import environment_diffuse
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


def frame(nenv, seed=188):
    rng = np.random.default_rng(seed)
    rotation = np.tile(np.eye(3, dtype=np.float32), (nenv, 1, 1))
    rotation[1::3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rotation[2::3] = [[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]]
    return dict(cubemap=rng.random((nenv, 6, 5, 5, 3), dtype=np.float32), face_valid=np.ones((nenv, 6), bool),
                env_xmat=rotation, normal=rng.standard_normal((nenv, 2, 4, 3), dtype=np.float32),
                valid=np.ones((nenv, 2, 4), bool))


def check(args, batches):
    from neuron_sim.render.lighting.environment_diffuse import kernel as diffuse

    expected = environment_diffuse(**args)
    nenv = len(args['valid'])
    assert len(batches) == (nenv + 127) // 128
    results = []
    for name, parts, ref in zip(diffuse.BINDING.writes, zip(*batches, strict=True), expected, strict=True):
        for part in parts:
            assert part.shape == (128, 1, 9 if name == 'coeff' else 8, 1 if name == 'hit' else 3)
        actual = np.concatenate(parts)[:nenv].reshape(ref.shape)
        results.append(actual)
        if name == 'hit':
            np.testing.assert_array_equal(actual, ref.astype(np.int32), strict=True)
            continue
        assert actual.dtype == ref.dtype == np.float32
        if name == 'irradiance':
            np.testing.assert_array_equal(actual[~expected[2]].view(np.uint32), 0)
        assert np.isfinite(actual).all() and np.isfinite(ref).all()
        error = abs(actual.astype(float) - ref)
        ratio = error / ((abs(ref.astype(float)) + 1) * LIMIT)
        worst = np.unravel_index(ratio.argmax(), ref.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], ref[worst])
    return tuple(results)


def compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.environment_diffuse import kernel as diffuse

    helper = compiled_support.namespace()
    initial = frame(7, 88)
    _, data = diffuse.bind(**initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = helper['compile_trn2'](program.function, *next(program.batches(data)),
                                             artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['Tensor'] > 0
    check(initial, [first])
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(3)]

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
    from neuron_sim.render.lighting.environment_diffuse import kernel as diffuse

    model, _ = diffuse.bind(**frame(1))
    program = diffuse.build(model)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    launch = program.simulate_batch if request.param == 'nki' else compiled(program, tmp_path_factory.mktemp('diffuse'))

    def execute(args):
        spec, data = diffuse.bind(**args)
        assert spec == model
        return check(args, [launch(*batch) for batch in program.batches(data)])

    return execute


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch(run, nenv):
    args = frame(nenv, nenv)
    args['face_valid'][::3, 1::2] = False
    args['valid'][::2, 1, 0] = False
    run(args)


@pytest.mark.parametrize('face', range(6))
def test_off_center(run, face):
    args = frame(7)
    cube = np.zeros((6, 5, 5, 3), np.float32)
    cube[face, 0, 3] = (1, 2, 4)
    args['cubemap'] = cube
    args['face_valid'] = np.eye(6, dtype=bool)[face]
    args['normal'][0, :2, :3] = np.stack([np.eye(3), -np.eye(3)])
    coeff, light, hit = run(args)
    assert hit.all() and (coeff[:, 0] > 0).all() and (light < 0).any()


def test_rebind(run):
    args = frame(129)
    args['env_xmat'] = np.eye(3, dtype=np.float32)
    before, _, _ = run(args)
    args['cubemap'][-1, 5, 4, 4] += [4, 1, 2]
    changed, direct, _ = run(args)
    np.testing.assert_array_equal(changed[:-1], before[:-1])
    assert not np.array_equal(changed[-1], before[-1])
    args['env_xmat'] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)
    rotated, indirect, _ = run(args)
    np.testing.assert_array_equal(changed, rotated)
    assert not np.array_equal(direct[-1], indirect[-1])
    args['face_valid'][-1, 5] = False
    masked, _, _ = run(args)
    assert not np.array_equal(masked[-1], rotated[-1])


def test_constant_and_black(run):
    args = frame(7)
    args['cubemap'][:] = [.25, .5, 1]
    args['cubemap'][0] = 0
    args['face_valid'][1] = False
    coeff, light, hit = run(args)
    assert hit[0].all() and not hit[1].any()
    np.testing.assert_array_equal(coeff[:2], 0)
    np.testing.assert_array_equal(light[:2], 0)
    target = np.pi * np.array([.25, .5, 1])
    assert (abs(light[2:] - target) <= LIMIT * (1 + target)).all()


def test_invalid_faces_and_surfaces(run):
    args = frame(7)
    args['cubemap'][0, :, 1, 1, 2] = np.nan
    args['cubemap'][1, 3, 0, 0, 0] = -np.inf
    args['cubemap'][2, 5, -1, -1, -1] = np.inf
    args['env_xmat'][3, 0, 2] = np.nan
    args['env_xmat'][4, 2, 1] = np.inf
    args['normal'][:, 0] = [[0, 0, 0], [np.nan, 1, 0], [0, np.inf, 1], [1, 0, -np.inf]]
    args['valid'][:, 1, 2] = False
    coeff, _, hit = run(args)
    np.testing.assert_array_equal(coeff[0], 0)
    assert not hit[[0, 3, 4]].any() and hit[[1, 2], 1, 0].all()
    assert (coeff[3:5, 0] > 0).all()


def test_extreme_normals(run):
    args = frame(7)
    args['normal'][:, 0] *= np.float32(2.**100)
    args['normal'][:, 1] *= np.float32(2.**-110)
    args['normal'][0, 1, 0] = [2.**-149, 0, 0]
    assert run(args)[2].all()


@pytest.mark.simulator
@pytest.mark.parametrize('samples', [0, 1])
def test_nki_launcher(samples):
    from neuron_sim.render.lighting.environment_diffuse import kernel as diffuse
    from tests.support import kernel_contract_checks as _testing

    args = frame(129)
    args['cubemap'] = args['cubemap'][:, :, :1, :1]
    args['normal'] = args['normal'][:, 0, :samples]
    args['valid'] = args['valid'][:, 0, :samples]
    model, data = diffuse.bind(**args)
    with _testing.simulator_only():
        result = launcher.run_segment(model, data, diffuse.BINDING.segment, device='sim')
    assert launcher.last_run()['executed'] == 'simulator'
    coeff, light, hit = environment_diffuse(**args)
    for actual, expected in ((result.coeff, coeff), (result.irradiance, light)):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert (abs(actual.astype(float) - expected) <= LIMIT * (1 + abs(expected.astype(float)))).all()
    np.testing.assert_array_equal(result.hit, hit, strict=True)


@pytest.mark.simulator
def test_nki_detect_fixed_coefficients(monkeypatch):
    from neuron_sim.render.lighting.environment_diffuse import kernel as diffuse

    args = frame(7)
    model, data = diffuse.bind(**args)
    project = diffuse._project

    def fixed(cx, spec, weights):
        ready = project(cx, spec, weights)
        coeff = cx.fields['coeff']
        cx.issue('fill', coeff, coeff, .25)
        return ready

    monkeypatch.setattr(diffuse, '_project', fixed)
    program = diffuse.build(model)
    batches = [program.simulate_batch(*batch) for batch in program.batches(data)]
    with pytest.raises(AssertionError, match='coeff'):
        check(args, batches)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def evaluate(cube, normal, coeff, light, faces=None, rotation=None, valid=None, mask=None):
    dtype = cube.dtype
    if faces is None:
        faces = np.ones(6, bool)
    if rotation is None:
        rotation = np.eye(3, dtype=dtype)
    if valid is None:
        valid = np.ones(normal.shape[:-1], bool)
    if mask is None:
        mask = valid
    with np.errstate(all='raise'):
        result, irradiance, hit = environment_diffuse(cube, faces, rotation, normal, valid)
    np.testing.assert_array_equal(hit, mask, strict=True)
    np.testing.assert_array_equal(irradiance[~mask], np.zeros_like(normal[~mask]))
    reference_check(result, coeff, dtype)
    reference_check(irradiance, light, dtype)


@pytest.mark.parametrize('size', [1, 3, 8, 64])
def test_constant(dtype, size):
    color = np.array([.25, 0, 1.5])
    cube = np.full((6, size, size, 3), color, dtype)
    normal = np.array([[[[1, 2, -3], [0, -4, 0]], [[0, 0, 1], [-1, 1, 0]]]], dtype)
    coeff = np.zeros((1, 9, 3))
    coeff[:, 0] = math.sqrt(4 * math.pi) * color
    evaluate(cube, normal, coeff, np.broadcast_to(math.pi * color, normal.shape))


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_linear_axis(dtype, axis):
    cube = np.empty((6, 5, 5, 3), dtype)
    slope = np.array([.5, -.75, 1.])
    for index, direction, _ in samples(5):
        cube[index] = 1 + direction[axis] * slope
    normal = np.array([[[1, 2, -2], [3, 0, 0], [0, -3, 0], [0, 0, 3]]], dtype)
    coeff = np.zeros((1, 9, 3))
    coeff[:, 0] = math.sqrt(4 * math.pi)
    coeff[:, 1 + axis] = math.sqrt(4 * math.pi / 3) * slope
    light = math.pi + 2 * math.pi / 3 * normal.astype(float)[..., axis, None] / 3 * slope
    evaluate(cube, normal, coeff, light)


def triangle(first, second, third):
    numerator = abs(np.dot(first, np.cross(second, third)))
    denominator = 1 + first @ second + second @ third + third @ first
    return 2 * math.atan2(numerator, denominator)


def samples(size):
    for face in range(6):
        pole = np.eye(3)[face // 2] * (-1 if face % 2 else 1)
        up = np.array([0, 1, 0]) if face not in (2, 3) else np.array([0, 0, -pole[1]])
        right = np.cross(up, pole)

        def ray(row, col, pole=pole, right=right, up=up):
            vector = size * pole + (2 * col - size) * right + (size - 2 * row) * up
            return vector / np.linalg.norm(vector)

        for row, col in np.ndindex(size, size):
            top, side = ray(row, col), ray(row, col + 1)
            bottom, left = ray(row + 1, col + 1), ray(row + 1, col)
            area = triangle(top, side, bottom) + triangle(top, bottom, left)
            yield (face, row, col), ray(row + .5, col + .5), area


def integrate(cube, local):
    coeff = np.zeros((9, 3))
    light = np.zeros_like(local, dtype=float)
    for index, direction, area in samples(cube.shape[1]):
        flux = cube[index].astype(float) * area
        east, north, up = direction
        coeff[0] += flux / math.sqrt(4 * math.pi)
        coeff[1:4] += np.outer(direction, flux) * math.sqrt(3 / (4 * math.pi))
        second = [2 * east * north, 2 * north * up, (2 * up**2 - north**2 - east**2) / math.sqrt(3),
                  2 * east * up, east**2 - north**2]
        coeff[4:] += np.outer(second, flux) * math.sqrt(15 / (16 * math.pi))
        cosine = local @ direction
        kernel = .25 + cosine / 2 + 5 / 32 * (3 * cosine**2 - 1)
        light += kernel[..., None] * flux
    return coeff, light


@pytest.mark.parametrize('face', range(6))
def test_off_center_texel(dtype, face):
    cube = np.zeros((6, 3, 3, 3), dtype)
    cube[face, 0, 2] = [2, 3, 1]
    cube[face, 1, 1] = [1, 0, 0]
    normal = np.array([[*np.eye(3), *-np.eye(3), [2, -1, 2]]], dtype)
    unit = normal.astype(float) / np.linalg.norm(normal.astype(float), axis=-1, keepdims=True)
    coeff, light = integrate(cube, unit)
    evaluate(cube, normal, coeff[None], light)


def test_six_colors_rotated_batch(dtype):
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, .5, 1], [1, 0, .25]], dtype)
    cube = np.broadcast_to(colors[:, None, None], (6, 4, 4, 3))
    env = np.arange(129)
    rotation = np.array([np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                         [[0, 0, 1], [1, 0, 0], [0, 1, 0]]], dtype)[env % 3]
    normal = np.broadcast_to(np.array([[1, 2, 2], [0, 0, -3], [-3, 0, 0]], dtype), (129, 3, 3))
    local = normal.astype(float).copy()
    local[1::3] = normal[1::3][:, :, [1, 0, 2]] * [1, -1, 1]
    local[2::3] = normal[2::3][:, :, [1, 2, 0]]
    coeff, light = integrate(cube, local / 3)
    evaluate(cube, normal, np.broadcast_to(coeff, (129, 9, 3)), light, rotation=rotation)
    gain = (env.astype(dtype) + 1) / 128
    maps = cube * gain[:, None, None, None, None]
    evaluate(maps, normal, coeff * gain[:, None, None], light * gain[:, None, None], rotation=rotation)


def test_invalid_faces(dtype):
    cube = np.ones((4, 6, 2, 2, 3), dtype)
    cube[0, 1, 0, 0, 1] = np.nan
    cube[0, 2, 1, 0, 2] = np.inf
    cube[2] = 0
    cube[3] = np.nan
    faces = np.zeros((4, 6), bool)
    faces[0, :3] = True
    faces[2:] = True
    normal = np.array([[1, 0, 0]] * 4, dtype)
    expected = np.zeros_like(cube[0])
    expected[0] = 1
    coeff, light = np.zeros((4, 9, 3)), np.zeros((4, 3))
    coeff[0], light[0] = integrate(expected, normal[0])
    evaluate(cube, normal, coeff, light, faces, mask=np.array([True, False, True, False]))


def test_invalid_surfaces(dtype):
    cube = np.ones((6, 1, 1, 3), dtype)
    normal = np.array([[[0, 0, 0], [np.nan, 0, 1], [0, np.inf, 2], [1, 1, 1], [0, 0, np.finfo(dtype).max]],
                       [[1, 0, 0]] * 5], dtype)
    rotation = np.stack([np.eye(3), np.full((3, 3), np.nan)]).astype(dtype)
    valid = np.ones((2, 5), bool)
    valid[0, 3] = False
    mask = np.zeros_like(valid)
    mask[0, 4] = True
    coeff = np.zeros((2, 9, 3))
    coeff[:, 0] = math.sqrt(4 * math.pi)
    light = np.zeros(normal.shape)
    light[mask] = math.pi
    evaluate(cube, normal, coeff, light, rotation=rotation, valid=valid, mask=mask)


@pytest.mark.parametrize('shape', [(5, 2, 2, 3), (6, 0, 0, 3), (6, 2, 3, 3), (6, 2, 2, 4)])
def test_bad_layout(shape):
    with pytest.raises(ValueError, match='square RGB'):
        environment_diffuse(np.zeros(shape), np.ones(6, bool), np.eye(3), np.ones((1, 3)), np.ones(1, bool))
