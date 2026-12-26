"""Closed-form fields and independent three-by-three cofactor checks.

Identical runtime frames for NKI and physical-memory trn2 BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_gradient_correction.reference import correct
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.broadcast_to(np.asarray(expected, np.float64), actual.shape)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max(initial=0) <= 1


def _star(dtype, nenv=1):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, .5, .25]], dtype)
    pair = [[0, 1], [2, 0], [0, 3], [4, 0]]
    grad = np.array([[1, .25, 0], [0, -1, .25], [.125, 0, 1], [-.5, -.25, 0]], dtype)
    return dict(pos=np.tile(pos, (nenv, 1, 1)), volume=np.tile(np.array([2, 1, 1.5, .75, .5], dtype), (nenv, 1)),
                valid=np.ones((nenv, 5), bool), pair=np.tile(pair, (nenv, 1, 1)),
                pair_valid=np.ones((nenv, 4), bool), grad_i=np.tile(grad, (nenv, 1, 1)),
                scalar=np.tile(np.array([1, 2, -1, 0, 3], dtype), (nenv, 1)), vector=np.tile(pos**2, (nenv, 1, 1)))


def _reference(data, center):
    pos = data['pos'][0].astype(float)
    values = np.column_stack((data['scalar'][0], data['vector'][0])).astype(float)
    moment = np.zeros((3, 3))
    raw = np.zeros((4, 3))
    for slot in np.flatnonzero(data['pair_valid'][0]):
        left, right = data['pair'][0, slot]
        if center not in (left, right):
            continue
        other = right if center == left else left
        gradient = data['grad_i'][0, slot].astype(float) * (1 if center == left else -1)
        for axis in range(3):
            weight = float(data['volume'][0, other]) * gradient[axis]
            moment[axis] += weight * (pos[other] - pos[center])
            raw[:, axis] += weight * (values[other] - values[center])
    first, second, third = moment
    cofactors = np.array([np.cross(second, third), np.cross(third, first), np.cross(first, second)])
    inverse = cofactors.T / (first @ cofactors[0])
    return moment, inverse, raw @ inverse.T


@pytest.mark.parametrize('repeat', [False, True])
def test_weighted_moment_and_nonaffine_fields(dtype, repeat):
    data = _star(dtype)
    if repeat:
        for key in ('pair', 'grad_i', 'pair_valid'):
            data[key] = data[key][:, [0, 1, 2, 3, 3]]
    original = {key: value.copy() for key, value in data.items()}
    result = correct(**data)
    moment, inverse, gradients = _reference(data, 0)
    _check(result['moment'][0, 0], moment, dtype)
    _check(result['correction'][0, 0], inverse, dtype)
    _check(result['scalar_grad'][0, 0], gradients[0], dtype)
    _check(result['vector_grad'][0, 0], gradients[1:], dtype)
    _check(result['moment'][0, 2], [[0, 0, 0], [0, 2, 0], [0, -.5, 0]], dtype)
    np.testing.assert_array_equal(result['neighbor_count'], [[4 + repeat, 1, 1, 1, 1 + repeat]])
    np.testing.assert_array_equal(result['rank'], [[3, 1, 1, 1, 1]])
    for key in original:
        np.testing.assert_array_equal(data[key], original[key])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_affine_boundary(dtype, nenv):
    data = _star(dtype, nenv)
    rng = np.random.default_rng(2309)
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
    rotation[:, :, 0] *= np.linalg.det(rotation)[:, None]
    data['pos'] = (data['pos'] @ rotation + rng.uniform(-1, 1, (nenv, 1, 3))).astype(dtype)
    data['grad_i'] = (data['grad_i'] @ rotation).astype(dtype)
    slope = np.array([.75, -1, .5]) @ rotation
    jacobian = np.array([[1, 0, -.25], [.25, -1, 0], [.5, .75, .125]]) @ rotation
    data['scalar'] = ((data['pos'] @ slope[..., None])[..., 0] + .25).astype(dtype)
    data['vector'] = (data['pos'] @ jacobian.swapaxes(-1, -2) - .5).astype(dtype)
    result = correct(**data)
    np.testing.assert_array_equal(result['corrected'], np.tile([True, False, False, False, False], (nenv, 1)))
    np.testing.assert_array_equal(result['no_response'], False)
    _check(result['scalar_grad'][:, 0], slope, dtype)
    _check(result['vector_grad'][:, 0], jacobian, dtype)
    for key in ('scalar_grad', 'vector_grad', 'correction'):
        np.testing.assert_array_equal(result[key][:, 1:], 0)


@pytest.mark.parametrize('case, rank', [('empty', 0), ('zero', 0), ('coincident', 0), ('line', 1), ('plane', 2)])
def test_rank_fallback(dtype, case, rank):
    data = _star(dtype)
    if case == 'empty':
        for key in ('pair', 'grad_i', 'pair_valid'):
            data[key] = data[key][:, :0]
    elif case == 'zero':
        data['grad_i'].fill(0)
    else:
        data['pos'][..., rank:] = 0
    result = correct(**data)
    assert result['rank'][0, 0] == rank
    assert result['neighbor_count'][0, 0] == (0 if case == 'empty' else 4)
    np.testing.assert_array_equal(result['corrected'], False)
    np.testing.assert_array_equal(result['no_response'], result['rank'] == 0)
    for key in ('scalar_grad', 'vector_grad', 'correction'):
        np.testing.assert_array_equal(result[key], 0)


def test_relative_rank_and_mixed_environments(dtype):
    data = _star(dtype, 3)
    data['grad_i'] *= np.array([2**-20, 1, 2**20], dtype)[:, None, None]
    data['pair_valid'][1, 2:] = False
    data['pair_valid'][2] = False
    result = correct(**data)
    np.testing.assert_array_equal(result['rank'][:, 0], [3, 2, 0])
    np.testing.assert_array_equal(result['corrected'][:, 0], [True, False, False])
    np.testing.assert_array_equal(result['no_response'][:, 0], [False, False, True])
    moment, inverse, gradients = _reference(data, 0)
    _check(result['moment'][0, 0], moment, dtype)
    _check(result['correction'][0, 0], inverse, dtype)
    _check(result['scalar_grad'][0, 0], gradients[0], dtype)
    _check(result['vector_grad'][0, 0], gradients[1:], dtype)


def test_constant_field_and_masked_padding(dtype):
    data = _star(dtype)
    data['scalar'].fill(2)
    data['vector'].fill(-3)
    data['pair_valid'][0, -1] = False
    data['pair'][0, -1] = [-1, 999]
    data['grad_i'][0, -1] = np.nan
    result = correct(**data)
    np.testing.assert_array_equal(result['rank'], [[3, 1, 1, 1, 0]])
    np.testing.assert_array_equal(result['no_response'], [[False, False, False, False, True]])
    np.testing.assert_array_equal(result['scalar_grad'], 0)
    np.testing.assert_array_equal(result['vector_grad'], 0)


@pytest.mark.parametrize('field, bad', [('valid', False), ('volume', 0), ('volume', np.inf), ('pos', np.nan),
                                        ('scalar', np.nan), ('vector', np.inf), ('grad_i', np.nan)])
def test_excluded_sample(dtype, field, bad):
    data = _star(dtype)
    data[field][0, -1] = bad
    result = correct(**data)
    np.testing.assert_array_equal(result['neighbor_count'], [[3, 1, 1, 1, 0]])
    np.testing.assert_array_equal(result['rank'], [[3, 1, 1, 1, 0]])
    data['pair_valid'][0, -1] = False
    moment, inverse, gradients = _reference(data, 0)
    _check(result['moment'][0, 0], moment, dtype)
    _check(result['correction'][0, 0], inverse, dtype)
    _check(result['scalar_grad'][0, 0], gradients[0], dtype)
    _check(result['vector_grad'][0, 0], gradients[1:], dtype)


@pytest.mark.parametrize('pair', [[0, 0], [-1, 1], [1, 5]])
def test_invalid_enabled_pair(dtype, pair):
    data = _star(dtype)
    data['pair'][0, 0] = pair
    with pytest.raises(ValueError, match='distinct'):
        correct(**data)


EPS = np.finfo(np.float32).eps
CASES = ('weighted', 'reverse', 'duplicates', 'constant', 'zero', 'coincident', 'line', 'plane', 'masked',
         'invalid', 'nonfinite', 'scaled', 'rotated', 'recovery', 'cutoff', 'multi_center')


def _frame(case, nenv=None):
    if nenv is None:
        nenv = 129 if case in ('rotated', 'recovery', 'cutoff') else 1 if case == 'weighted' else 7
    data = _star(np.float32, nenv)
    pos, grad, pair = data['pos'], data['grad_i'], data['pair']
    if case == 'reverse':
        pair[::2] = pair[::2, :, ::-1].copy()
        grad[::2] *= -1
    elif case == 'duplicates':
        pair[:, -1] = pair[:, 0]
        grad[:, -1] = grad[:, 0]
    elif case == 'constant':
        data['scalar'].fill(-3)
        data['vector'].fill(2)
    elif case == 'zero':
        grad.fill(0)
    elif case in ('coincident', 'line', 'plane'):
        pos[..., ('coincident', 'line', 'plane').index(case):] = 0
    elif case == 'masked':
        data['pair_valid'][::2] = False
        data['pair_valid'][:, -1] = False
        pair[~data['pair_valid']] = [-1, 900]
        grad[~data['pair_valid']] = np.nan
    elif case == 'invalid':
        data['valid'][::2, 2] = False
        data['volume'][1::2, 3] = -2
        data['volume'][-1, 0] = 0
    elif case == 'nonfinite':
        for env, name in enumerate(('pos', 'volume', 'grad_i', 'scalar', 'vector')):
            data[name][env, 1] = np.inf if env % 2 else np.nan
        data['vector'][5, 0, 1] = -np.inf
    elif case == 'scaled':
        grad *= np.exp2(np.arange(-3, 4, dtype=np.float32) * 16)[:, None, None]
    elif case == 'rotated':
        rotation, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(nenv, 3, 3)))
        pos[:] = pos @ rotation
        grad[:] = grad @ rotation
        data['scalar'][:] = pos @ [.5, -.75, 1.25] + .125
        data['vector'][:] = pos @ [[1, 2, 0], [.5, 0, -1], [0, -.5, .25]]
    elif case == 'recovery':
        data['pair_valid'][1::3, 2:] = False
        data['valid'][2::3, 0] = False
        data['volume'][:, 1] += np.arange(nenv, dtype=np.float32) / 128
        pos[:, 3, 2] += np.arange(nenv, dtype=np.float32) / 256
        data['valid'][-1] = True
        pair[-1, 3] = [0, 4]
        grad[-1, 3] *= -1
    elif case == 'cutoff':
        data['pair_valid'][:, 3] = False
        data['volume'].fill(1)
        grad[:, :3] = np.diag([1, -1, 1])
        grad[:2, 2, 2] = [3 * EPS, 4 * EPS]
    elif case == 'multi_center':
        pair[:, 3] = [1, 2]
        pair[1::2, 2] = [3, 1]
        pair[1::2, 1] = [1, 4]
        grad[1::2, 1] = [1, .25, .5]
    return data


def _kernel_check(case, data, actual):
    reference = correct(**data)
    assert actual.keys() == reference.keys()
    full = reference['corrected']
    for name, expected in reference.items():
        result = actual[name]
        assert result.shape == expected.shape and result.dtype == expected.dtype
        if expected.dtype != np.float32:
            np.testing.assert_array_equal(result, expected, strict=True)
            continue
        assert np.isfinite(result).all()
        if name != 'moment':
            np.testing.assert_array_equal(result[~full].view(np.uint32), 0)
        error = np.abs(result.astype(float) - expected)
        ratio = error / (16 * EPS * (1 + np.abs(expected.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (case, name, worst, result[worst], expected[worst])
    if case == 'cutoff':
        np.testing.assert_array_equal(actual['rank'][:2, 0], [2, 3])
        matrix = reference['moment'][1, 0].astype(float)
        solution = np.column_stack((actual['correction'][1, 0], actual['scalar_grad'][1, 0],
                                    actual['vector_grad'][1, 0].T)).astype(float)
        fields = np.column_stack((data['scalar'][1], data['vector'][1]))
        raw = data['grad_i'][1, :3].T @ ((fields[1:4] - fields[0]) * np.array([[1], [-1], [1]], np.float32))
        rhs = np.column_stack((np.eye(3), raw))
        bound = 16 * EPS * (np.abs(matrix) @ np.abs(solution) + np.abs(rhs) + 1)
        residual = np.abs(matrix @ solution - rhs) / bound
        assert residual.max() <= 1 and 1 / len(full) <= .02
    if case == 'recovery':
        np.testing.assert_array_equal(full[[0, 1, 2, 128], 0], [True, False, False, True])
    if case == 'rotated':
        for name, slope in [('scalar_grad', [.5, -.75, 1.25]),
                            ('vector_grad', [[1, .5, 0], [2, 0, -.5], [0, -1, .25]])]:
            error = np.abs(actual[name][:, 0] - slope)
            assert np.all(error <= 16 * EPS * (1 + np.abs(slope)))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.sph.core.sph_gradient_correction import kernel
    from tests.support import kernel_contract_checks as _testing

    data = _frame(case)
    with _testing.simulator_only():
        result = kernel.correct(**data)
    _kernel_check(case, data, result)


@pytest.mark.simulator
def test_level1_empty_and_invalid():
    from neuron_sim.sph.core.sph_gradient_correction import kernel
    from tests.support import kernel_contract_checks as _testing

    data = _frame('weighted')
    data['pair'][0, 0] = [1, 1]
    with pytest.raises(ValueError, match='distinct'):
        kernel.correct(**data)
    for name in ('pair', 'pair_valid', 'grad_i'):
        data[name] = data[name][:, :0]
    with _testing.simulator_only():
        result = kernel.correct(**data, G=2)
    _kernel_check('empty', data, result)


@pytest.mark.simulator
def test_level1_grouped_rotation():
    from neuron_sim.sph.core.sph_gradient_correction import kernel
    from tests.support import kernel_contract_checks as _testing

    data = _frame('rotated', 2048)
    with _testing.simulator_only():
        result = kernel.correct(**data, G=4)
    _kernel_check('rotated', data, result)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_gradient_correction import kernel

    folder = tmp_path_factory.mktemp('sph_gradient')
    compiler = compiled_support.namespace()
    leaf = kernel.build(5, 4)
    initial = _frame('weighted')
    args = next(leaf.batches(SimpleNamespace(nenv=1, **initial)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0 and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == 16
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{idx}-birsim.npy' for idx in range(len(leaf.writes))]

    def replay(inputs):
        for name, value in zip(leaf.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    for original, repeated in zip(first, replay(args), strict=True):
        np.testing.assert_array_equal(original, repeated, strict=True)
    return leaf, replay


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, compiled):
    from neuron_sim.sph.core.sph_gradient_correction import kernel

    leaf, replay = compiled
    data = _frame(case)
    nenv = len(data['pos'])
    batches = [replay(args) for args in leaf.batches(SimpleNamespace(nenv=nenv, **data))]
    assert len(batches) == (nenv + 127) // 128
    actual = {}
    for name, outputs, (tail, dtype) in zip(leaf.writes, zip(*batches, strict=True), kernel._OUTPUTS, strict=True):
        values = np.concatenate(outputs)
        assert values.shape == (128 * len(batches), 1, 5, int(np.prod(tail)))
        assert values.dtype == (np.int32 if dtype is bool else dtype)
        if dtype is bool:
            assert np.isin(values, (0, 1)).all()
        actual[name] = values[:nenv].reshape(nenv, 5, *tail).astype(dtype)
    _kernel_check(case, data, actual)
