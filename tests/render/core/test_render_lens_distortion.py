"""Compare dynamic camera frames with the reference on both simulation levels.

The reference maps are first checked against an independent scalar Brown-Conrady model.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.core.render_lens_distortion.reference import render_lens_distortion
from neuron_sim.render.core.render_lens_distortion.reference import render_lens_distortion as kernel_reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def scalar_forward(right, up, coefficients):
    k1, k2, p1, p2, k3 = coefficients
    squared = right**2 + up**2
    radial = 1 + k1 * squared + k2 * squared**2 + k3 * squared**3
    return (right * radial + 2 * p1 * right * up + p2 * (3 * right**2 + up**2),
            up * radial + p1 * (right**2 + 3 * up**2) + 2 * p2 * right * up)


def reference(calibration, coefficients, width, height, inverse, enabled):
    shape = (*calibration.shape[:2], height, width)
    samples = np.zeros((*shape, 2))
    rays = np.zeros((*shape, 3))
    valid = np.zeros(shape, bool)
    for index in np.ndindex(shape):
        env, camera, row, column = index
        if not enabled[env, camera]:
            continue
        fx, fy, cx, cy = calibration[env, camera].tolist()
        params = coefficients[env, camera].tolist()
        target_x, target_y = (column + .5 - cx) / fx, (cy - row - .5) / fy
        right, up = target_x, target_y
        if inverse:
            for _ in range(48):
                projected_x, projected_y = scalar_forward(right, up, params)
                right += target_x - projected_x
                up += target_y - projected_y
            sample_x, sample_y = right, up
        else:
            sample_x, sample_y = scalar_forward(right, up, params)
        pixel_x, pixel_y = cx + fx * sample_x, cy - fy * sample_y
        if 0 <= pixel_x < width and 0 <= pixel_y < height:
            valid[index] = True
            samples[index] = pixel_x, pixel_y
            rays[index] = np.array([right, up, -1]) / math.hypot(right, up, 1)
    return samples, rays, valid


@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_asymmetric_views(dtype, inverse, nenv):
    calibration = np.tile(np.array([[6.25, 4.75, 2.125, 1.625], [5.5, 7.75, 3.25, .875]], dtype), (nenv, 1, 1))
    calibration[:, 0, 2] += np.arange(nenv, dtype=dtype) / 512
    coefficients = np.tile(np.array([[.09, -.012, 0, 0, .007], [-.055, .012, .018, -.011, -.003]], dtype),
                           (nenv, 1, 1))
    coefficients[:, 1, 3] += np.arange(nenv, dtype=dtype) / 8192
    enabled = np.ones((nenv, 2), bool)
    enabled[3::5, 0] = False
    enabled[1::7, 1] = False
    result = render_lens_distortion(calibration, coefficients, 6, 4, enabled, inverse=inverse)
    samples, rays, valid = reference(calibration, coefficients, 6, 4, inverse, enabled)
    np.testing.assert_array_equal(result.valid, valid, strict=True)
    check(result.sample_xy, samples, dtype)
    check(result.ray, rays, dtype)
    if inverse:
        restored = []
        centers = []
        for env, camera, row, column in np.argwhere(valid):
            fx, fy, cx, cy = calibration[env, camera].tolist()
            pixel_x, pixel_y = result.sample_xy[env, camera, row, column].tolist()
            horizontal, vertical = scalar_forward((pixel_x - cx) / fx, (cy - pixel_y) / fy,
                                                  coefficients[env, camera].tolist())
            restored.append((cx + fx * horizontal, cy - fy * vertical))
            centers.append((column + .5, row + .5))
        check(np.asarray(restored, dtype), centers, dtype)


@pytest.mark.parametrize('inverse', [False, True])
def test_identity_centers_and_camera_axes(dtype, inverse):
    calibration = np.array([[[3.7, 8.3, 1.5, .5]]], dtype)
    result = render_lens_distortion(calibration, np.zeros(5), 4, 3, inverse=inverse)
    rows, columns = np.indices((3, 4), dtype=dtype)
    expected = np.stack((columns, rows), axis=-1) + .5
    np.testing.assert_array_equal(result.sample_xy, expected[None, None], strict=True)
    assert result.valid.all()
    np.testing.assert_array_equal(result.ray[0, 0, 0, 1], [0, 0, -1])
    assert result.ray[0, 0, 1, 0, 0] < 0 < result.ray[0, 0, 1, 2, 0]
    assert result.ray[0, 0, 1, 1, 1] < 0
    check(np.linalg.norm(result.ray, axis=-1), np.ones(result.valid.shape), dtype)


def test_tangential_offsets(dtype):
    result = render_lens_distortion(np.array([[[2, 4, .5, 1.5]]], dtype), [0, 0, .125, -.25, 0],
                                    4, 3, inverse=False)
    check(result.sample_xy[0, 0, 1, 1], [1.125, 1.375], dtype)
    check(result.sample_xy[0, 0, 0, 0], [.46875, .40625], dtype)


def assert_mask(result, expected):
    np.testing.assert_array_equal(result.valid, np.asarray(expected, bool), strict=True)
    for field in (result.sample_xy, result.ray):
        np.testing.assert_array_equal(field[~result.valid], np.zeros_like(field[~result.valid]), strict=True)


def test_outside_without_clamping(dtype):
    calibration = np.array([[[1, 1, 1.5, .5]]], dtype)
    result = render_lens_distortion(calibration, [.75, 0, 0, 0, 0], 3, 1, inverse=False)
    assert_mask(result, [[[[False, True, False]]]])
    result = render_lens_distortion(calibration, [-.1, 0, 0, 0, 0], 3, 1)
    assert_mask(result, [[[[True, True, True]]]])
    assert 0 < result.sample_xy[0, 0, 0, 0, 0] < .5


def test_inverse_outside_horizontal_and_vertical(dtype):
    calibration = np.array([[[5, 5, 5.5, .5]]], dtype)
    coefficients = [-.1, 0, 0, 0, 0]
    horizontal = render_lens_distortion(calibration, coefficients, 11, 1)
    vertical = render_lens_distortion(calibration[..., [1, 0, 3, 2]], coefficients, 1, 11)
    inside = np.array([False] + [True] * 9 + [False])
    assert_mask(horizontal, inside.reshape(1, 1, 1, 11))
    assert_mask(vertical, inside.reshape(1, 1, 11, 1))


@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('radial', [[.5, -.5], [-.5, 0]])
def test_singular_or_folded_neighbor(dtype, inverse, radial):
    calibration = np.array([[[1, 1, .5, .5]]], dtype)
    with np.errstate(all='raise'):
        result = render_lens_distortion(calibration, [*radial, 0, 0, 0], 2, 1, inverse=inverse)
    assert_mask(result, [[[[True, False]]]])


def test_inverse_exhausted_steps(dtype):
    result = render_lens_distortion(np.array([[[1, 1, .5, .5]]], dtype), [1e9, 0, 0, 0, 0], 2, 1)
    assert_mask(result, [[[[True, False]]]])


@pytest.mark.parametrize('inverse', [False, True])
def test_tangential_singular_cross_term(dtype, inverse):
    calibration = np.array([[[1, 1, .5, 1.5]]], dtype)
    result = render_lens_distortion(calibration, [0, 0, .5, 0, 0], 2, 3, inverse=inverse)
    assert not result.valid[0, 0, 1, 1]
    assert result.valid[0, 0, 1, 0]


def test_disabled_and_bad_views_are_isolated(dtype):
    calibration = np.array([[[1, 2, .5, .5], [0, np.nan, 1, 0], [1, 2, .5, .5], [1, -1, .5, .5]]], dtype)
    coefficients = np.zeros((4, 5), dtype)
    coefficients[1] = np.inf
    with np.errstate(all='raise'):
        result = render_lens_distortion(calibration, coefficients, 1, 1, [False, False, True, True])
    assert_mask(result, [[[[False]], [[False]], [[True]], [[False]]]])
    np.testing.assert_array_equal(result.ray[0, 2, 0, 0], [0, 0, -1])


def frame(case):
    count = {'zero': 1, 'tail': 129}.get(case, 7)
    calibration = np.tile(np.array([[3, 2, 2.5, 1.5], [4, 3.5, 1.8, 2.1]], np.float32), (count, 1, 1))
    coeff = np.zeros((count, 2, 5), np.float32)
    enabled = np.ones((count, 2), bool)
    if case == 'zero':
        return calibration, coeff[0, 0], 5, 4, True
    if case == 'tangent':
        coeff[:, :, 2:4] = [[.04, -.06], [-.035, .025]]
        return calibration, coeff[0], 5, 4, [True, True]
    if case == 'outside':
        calibration[:, 0] = [5, 4, -.5, 1.5]
        coeff[:, :, 0] = [-.1, 1.5]
    elif case == 'singular':
        calibration[:] = [1, 1, .5, 1.5]
        coeff[:, 0, :2] = [.5, -.5]
        coeff[:, 1, 2] = .5
        coeff[1, 0, :2] = [1000, -600.1999]
    elif case == 'bad':
        calibration[:4, 0, 0] = [0, -1, np.nan, np.inf]
        calibration[4, 0, 1] = 0
        coeff[5, 0, 4] = np.inf
        enabled[6, 0] = False
    elif case == 'steps':
        calibration[:] = [1, 1, .5, .5]
        coeff[:, :, 0] = [4000, 10000]
    elif case == 'tail':
        coeff[:] = [[.25, -.04, .018, -.035, .009], [.11, .07, -.031, .01, -.006]]
        coeff[:, 1, 2] += np.arange(count) / 1600
        calibration[:, 0, 0] += np.arange(count) / 100
        enabled[-1, 1] = False
    else:
        raise ValueError(case)
    return calibration, coeff, 5, 4, enabled


def compile_once(kernel, batch, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == 6
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    tables = (work / 'act_info.json').resolve(strict=True)
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return first, replay


def kernel_check(case, inputs, inverse, batches):
    from neuron_sim.render.core.render_lens_distortion import kernel as lens

    expected = kernel_reference(*inputs, inverse=inverse)
    count = len(expected.valid)
    assert len(batches) == (count + 127) // 128
    for index, outputs in enumerate(batches):
        env = 128 * index + np.arange(128)
        env[env >= count] = 0
        for name, output, field in zip(lens.BINDING.writes, outputs, expected, strict=True):
            assert output.shape == (128, 1, 2, field.size // (count * 2))
            target = field[env]
            actual = output.reshape(target.shape)
            if name == 'valid':
                assert_array_equal(actual, target.astype(np.int32), strict=True)
                continue
            assert actual.dtype == target.dtype == np.float32
            assert_array_equal(actual[~expected.valid[env]], 0.)
            error = np.abs(actual.astype(np.float64) - target)
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64)))
            ratio = (error / bound).max()
            assert ratio <= 1
            if case == 'zero' and name == 'sample_xy':
                assert_array_equal(actual, target)
    valid = expected.valid
    if case == 'outside':
        assert not valid[0, 0 if inverse else 1, 1, 4]
    elif case == 'bad':
        assert not valid[:, 0].any() and valid[:, 1].all()
    elif case == 'steps' and inverse:
        assert_array_equal(valid[0, :, 0, 1], [True, False])
    elif case == 'singular':
        assert not valid[:2, :, 1, 1].any() and valid[:2, :, 1, 0].all()
    elif case == 'tail':
        assert valid[0, 1].all() and not valid[128, 1].any()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[False, True], ids=['forward', 'inverse'])
def run(request, level, tmp_path_factory):
    from neuron_sim.render.core.render_lens_distortion import kernel as lens
    from tests.support import kernel_contract_checks as _testing

    inverse = request.param
    initial = frame('zero')
    spec, data = lens.bind(*initial, inverse=inverse)
    kernel = lens.build(spec)
    assert kernel is lens.build(spec)
    if level == 'trn2':
        first, launch = compile_once(kernel, next(kernel.batches(data)), tmp_path_factory.mktemp('lens'))
        kernel_check('zero', initial, inverse, [first])
    else:
        def launch(*args):
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)

    def evaluate(case, inputs):
        layout, bound = lens.bind(*inputs, inverse=inverse)
        assert layout == spec
        batches = [launch(*batch) for batch in kernel.batches(bound)]
        kernel_check(case, inputs, inverse, batches)
        return batches[0]

    return evaluate


@pytest.mark.parametrize('case', ['zero', 'tangent', 'outside', 'bad', 'singular', 'steps', 'tail'])
def test_frames(run, case):
    run(case, frame(case))


def test_same_build(run):
    inputs = frame('tangent')
    baseline = run('tangent', inputs)
    inputs[1][:] = 0.
    identity = run('zero', inputs)
    assert not np.array_equal(baseline[0], identity[0])
    inputs[0][:, 0, 2] += .75
    shifted = run('zero', inputs)
    assert_array_equal(shifted[0], identity[0])
    assert not np.array_equal(shifted[1], identity[1])


@pytest.mark.simulator
def test_nki_public_map():
    from neuron_sim.render.core.render_lens_distortion import kernel as lens
    from tests.support import kernel_contract_checks as _testing

    inputs = (np.array([[[1, 1, .5, .5]]], np.float32), [0, 0, 0, 0, 0], 2, 1)
    with _testing.simulator_only():
        result = lens.render_lens_distortion(*inputs)
    assert_array_equal(result.valid, np.ones((1, 1, 1, 2), bool), strict=True)
    assert_array_equal(result.sample_xy[0, 0, 0], [[.5, .5], [1.5, .5]])
    assert_array_equal(result.ray[0, 0, 0, 0], [0., 0., -1.])
