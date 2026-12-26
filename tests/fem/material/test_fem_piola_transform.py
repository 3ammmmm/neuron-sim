"""First Piola stress: independent exact fixtures, runtime isolation and trn2 replay, then rebinding one
scheduled trn2 first-Piola program across physical batches.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.material.fem_first_piola import fem_first_piola as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

STRESS = np.array([[3, -2, 1], [-2, 5, 4], [1, 4, -3]], np.float32)
SHEAR = np.array([[1, 2, 0], [0, 1, -1], [0, 0, 1]], np.float32)


def _check(inputs, expected, *, G=1):
    from neuron_sim.fem.material import fem_piola_transform as kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only(), np.errstate(all='raise'):
        result = kernel.fem_first_piola(*inputs, G=G)
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(result, numpy_ref(*inputs), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('mapping, expected', [
    (np.eye(3), STRESS),
    (np.diag([2, 0.5, 3]), [[6, -4, 2], [-1, 2.5, 2], [3, 12, -9]]),
    (SHEAR, [[-1, 8, 9], [-3, 1, 7], [1, 4, -3]]),
    (np.roll(np.eye(3), -1, axis=0), [[-2, 5, 4], [1, 4, -3], [3, -2, 1]]),
    (np.diag([1, 0, -1]), [[3, -2, 1], [0, 0, 0], [-1, -4, 3]]),
    (np.ones((3, 3)), [[2, 7, 2]] * 3),
    (np.zeros((3, 3)), np.zeros((3, 3))),
], ids=['identity', 'stretch', 'shear', 'rotation', 'rank_two', 'rank_one', 'collapse'])
def test_analytic(mapping, expected):
    inputs = (np.array([[mapping]], np.float32), STRESS[None, None], True)
    _check(inputs, np.array([[expected]], np.float32))


@pytest.mark.simulator
def test_operand_axes():
    material = np.arange(9, dtype=np.float32).reshape(3, 3)
    expected = np.array([[6, 9, 12], [-3, -3, -3], [6, 7, 8]], np.float32)
    assert not np.array_equal(expected, material @ SHEAR)
    assert not np.array_equal(expected, expected.T)
    _check((SHEAR[None, None], material[None, None], True), expected[None, None])


def _batch(nenv):
    rotation = np.roll(np.eye(3), -1, axis=0)
    mappings = np.array([np.eye(3), np.diag([2, 3, 0.5]), SHEAR, rotation, SHEAR, SHEAR], np.float32)
    factors = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None, None]
    gradient = mappings * (factors / 128)
    stress = np.broadcast_to(STRESS, gradient.shape).copy()
    stress *= np.arange(1, 7, dtype=np.float32)[None, :, None, None]
    stress += (factors % 7) * np.eye(3, dtype=np.float32)
    stress[:, 4] = 0
    valid = np.ones((nenv, 6), bool)
    valid[:, 5] = False
    valid[1::3, 1] = False
    gradient[~valid] = [np.inf, np.nan, np.finfo(np.float32).max]
    stress[~valid] = [0, -np.inf, np.finfo(np.float32).max]
    return gradient, stress, valid


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, G', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_runtime_isolation(nenv, G):
    from neuron_sim.fem.material import fem_piola_transform as kernel

    program = kernel.build(rows=6, G=G)
    assert program.reads == ('gradient', 'second_piola', 'valid')
    assert program.writes == ('first_piola',)
    gradient, stress, valid = _batch(nenv)
    with patch.object(kernel, 'build', return_value=program), patch.object(
        program, 'simulate_batch', wraps=program.simulate_batch,
    ) as launch:
        for inputs in [(gradient, stress, valid), (gradient[:, ::-1], -stress[:, ::-1], valid[:, ::-1])]:
            mapping, material, mask = inputs
            expected = np.zeros_like(mapping)
            expected[mask] = np.einsum('nij,njk->nik', mapping[mask], material[mask], dtype=np.float64)
            _check(inputs, expected, G=G)
        assert launch.call_count == 2 * ((nenv + 128 * G - 1) // (128 * G))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_rotations_and_broadcast(nenv):
    axes = np.random.default_rng(104).normal(size=(nenv, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    rotations = (2 * axes[:, :, None] * axes[:, None, :] - np.eye(3)).astype(np.float32)
    gradient = np.broadcast_to(rotations[:, None], (nenv, 2, 3, 3))
    stress = np.broadcast_to(np.array([[0, 2, 0], [2, 0, 0], [0, 0, -1]], np.float32), gradient.shape)
    expected = np.zeros_like(gradient)
    expected[:, 0] = rotations[:, :, [1, 0, 2]] * [2, 2, -1]
    _check((gradient, stress, [True, False]), expected)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_products(nenv):
    rng = np.random.default_rng(4104)
    gradient, samples = rng.integers(-128, 129, (2, nenv, 4, 3, 3)).astype(np.float32) / 128
    stress = samples + samples.swapaxes(-1, -2)
    expected = np.einsum('...ij,...jk->...ik', gradient, stress, dtype=np.float64)
    _check((gradient, stress, True), expected.astype(np.float32))


@pytest.mark.simulator
def test_valid_nonfinite():
    gradient = np.array([[SHEAR, SHEAR]], np.float32)
    gradient[0, 0, 1, 0] = np.nan
    gradient[0, 1, 2, 0] = np.inf
    stress = np.broadcast_to(STRESS, gradient.shape)
    expected = np.broadcast_to(SHEAR @ STRESS, gradient.shape).copy()
    expected[0, 0, 1] = np.nan
    expected[0, 1, 2] = [np.inf, -np.inf, np.inf]
    with np.errstate(invalid='ignore'):
        _check((gradient, stress, True), expected)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.fem.material import fem_piola_transform as kernel

    inputs = _batch(129)
    program = kernel.build(G=2, rows=6)
    args = []
    for field, shape, dtype in zip(inputs, program.shapes, program.dtypes, strict=True):
        packed = np.zeros(shape, dtype)
        packed.reshape(256, 6, -1)[:129] = field.reshape(129, 6, -1)
        args.append(packed)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    neff, result = compile_trn2(program.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    output = result.reshape(256, 6, 3, 3)
    np.testing.assert_array_equal(output[:129], numpy_ref(*inputs), strict=True)
    np.testing.assert_array_equal(output[129:], 0)


READS = ('gradient', 'second_piola', 'valid')
MATRIX = (128, 1, 4, 9)
MASK = (128, 1, 4, 1)


def frame(nenv):
    scale = 1 + np.arange(nenv * 4, dtype=np.float32).reshape(nenv, 4, 1, 1) / 512
    gradient = scale * np.array([[1, .5, -.25], [-.25, 1, .25], [.25, -.5, 1]], np.float32)
    stress = (3.5 - scale) * np.array([[2, -1, 3], [-1, 4, 2], [3, 2, -2]], np.float32)
    stress[..., 0, 0] += scale[..., 0, 0]
    valid = np.ones((nenv, 4), bool)
    valid[:, 2] = np.arange(nenv) % 2 != 0
    valid[:, 3] = False
    gradient[:, 3] = np.nan
    stress[:, 3] = [np.inf, -np.inf, np.nan]
    return gradient, stress, valid


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.material import fem_piola_transform as kernel
    from neuron_sim.runtime.conv import CAPACITY

    leaf = kernel.build(G=1, rows=4)
    assert (leaf.segment, leaf.reads, leaf.writes, leaf.G) == ('fem_piola_transform', READS, ('first_piola',), 1)
    assert leaf.shapes == (MATRIX, MATRIX, MASK)
    assert leaf.dtypes == (np.float32, np.float32, np.int32)
    folder = tmp_path_factory.mktemp('piola')
    compiler = compiled_support.namespace()
    initial = frame(128)
    args = next(leaf.batches(SimpleNamespace(nenv=128, **dict(zip(READS, initial, strict=True)))))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, output = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff) == folder / 'kernel.neff' and Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    np.testing.assert_array_equal(output, numpy_ref(*initial).reshape(MATRIX), strict=True)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= CAPACITY

    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    result = work / 'value_output_0-birsim.npy'

    def replay(ports):
        for name, port in zip(READS, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        result.unlink()
        launch = subprocess.run(
            [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
             '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
            cwd=work, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        assert launch.stdout.count('bir_sim_0 finished') == 1, launch.stdout
        return np.load(result)

    return leaf, replay


def run(compiled, inputs, label):
    leaf, replay = compiled
    gradient, stress, valid = inputs
    nenv = len(valid)
    data = SimpleNamespace(nenv=nenv, gradient=gradient, second_piola=stress, valid=valid)
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(gradient, stress, valid)
    chunks = []
    for batch, ports in enumerate(leaf.batches(data)):
        start = batch * 128
        count = min(128, nenv - start)
        indices = np.zeros(128, dtype=int)
        indices[:count] = np.arange(start, start + count)
        for port, source, shape, dtype in zip(ports, inputs, leaf.shapes, leaf.dtypes, strict=True):
            np.testing.assert_array_equal(port, source[indices].astype(dtype).reshape(shape), strict=True)
        output = replay(ports)
        assert output.shape == MATRIX and output.dtype == np.float32
        tile = output.reshape(128, 4, 3, 3)
        np.testing.assert_array_equal(tile[count:], expected[indices[count:]], strict=True)
        chunks.append(tile[:count])
    assert len(chunks) == (nenv + 127) // 128
    actual = np.concatenate(chunks)
    np.testing.assert_array_equal(actual[~valid], 0)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], strict=True)
    np.testing.assert_array_equal(actual, expected, strict=True)
    return actual


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('field, axis', [
    ('gradient', 0), ('gradient', 1), ('gradient', 2),
    ('second_piola', 0), ('second_piola', 1), ('second_piola', 2), ('valid', None),
])
def test_rebind(compiled, nenv, axis, field):
    initial = frame(nenv)
    gradient, stress, valid = initial
    product = gradient[:, :2] @ stress[:, :2]
    assert np.all(np.any(product != product.swapaxes(-1, -2), axis=(-2, -1)))
    assert np.all(np.any(product != stress[:, :2] @ gradient[:, :2], axis=(-2, -1)))
    changed = tuple(value.copy() for value in initial)
    response = np.zeros_like(gradient, bool)
    if field == 'gradient':
        changed[0][-1, 1, axis, (axis + 1) % 3] += .5
        response[-1, 1, axis, :] = True
    elif field == 'second_piola':
        changed[1][-1, 1, (axis + 1) % 3, axis] -= .5
        response[-1, 1, :, axis] = True
    else:
        changed[2][:, 1:3] = ~valid[:, 1:3]
        response[:, 1:3] = True
    first = run(compiled, initial, 'A')
    second = run(compiled, changed, 'B')
    restored = run(compiled, initial, 'A-restored')
    np.testing.assert_array_equal(second != first, response)
    np.testing.assert_array_equal(restored, first, strict=True)


@pytest.mark.compiled
def test_nonfinite(compiled):
    gradient, stress, valid = frame(7)
    gradient[0, 0, 1, 2] = np.nan
    gradient[-1, 1, 2, 0] = np.inf
    actual = run(compiled, (gradient, stress, valid), 'nonfinite')
    assert np.isnan(actual[0, 0, 1]).all()
    np.testing.assert_array_equal(actual[-1, 1, 2], [np.inf, -np.inf, np.inf])
