"""Inline reciprocal and guarded division in the NKI simulator and as a trn2 compiled program.

The last part freezes runtime denominators and replays the production inline reciprocal.
"""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled

BACKENDS = ('nki', 'compiled')


def program(emit, shape):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    cx = conv.Context(shape[1])
    source = cx.temp(*shape[2:])
    result = emit(cx, source)
    results = result if isinstance(result, tuple) else (result,)
    assert cx.live == 4 * shape[1] * sum(np.prod(tile.shape) for tile in (source, *results))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in results)
    cx.instructions["DMA"] += 1 + len(results)

    @nki.jit
    def kernel(data):
        slots = [nl.ndarray(size, dtype=nl.float32, buffer=nl.sbuf) for size in shapes]
        nisa.dma_copy(dst=slots[0], src=data)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel, cx


def run(emit, data, folder=None):
    import nki

    from neuron_sim.primitives import prim_recip, prim_rsqrt
    from neuron_sim.primitives.prim_recip import emit_recip

    if emit in (emit_recip, prim_rsqrt.emit_rsqrt):
        module = prim_recip if emit is emit_recip else prim_rsqrt
        kernel = module.build(G=data.shape[1], rows=data.shape[2], width=data.shape[3]).function
    else:
        kernel, _ = program(emit, data.shape)
    if folder is None:
        outputs = nki.simulate(kernel)(data)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, data, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    return outputs if isinstance(outputs, tuple) else (outputs,)


def samples():
    data = np.geomspace(1e-30, 1e30, 128 * 2 * 6).astype('f')
    limits = np.finfo('f')
    data[1::3] *= -1
    data[12:26] = [0., -0., -4., np.inf, -np.inf, np.nan, limits.max, -limits.max, limits.smallest_subnormal,
                   -limits.smallest_subnormal, .75 * limits.tiny, -.75 * limits.tiny, limits.tiny, -limits.tiny]
    data[26] = -np.nan
    for index, exponent in enumerate((-64, -42, -40, 40, 42, 64)):
        edge = np.float32(2.**exponent)
        start = 27 + 3 * index
        data[start:start + 3] = [np.nextafter(edge, np.float32(0)), edge, np.nextafter(edge, np.float32(np.inf))]
    return data.reshape(128, 2, 3, 2)


def check_values(got, expected, maxulp=4):
    for classify in (np.isnan, np.isposinf, np.isneginf, np.isfinite):
        np.testing.assert_array_equal(classify(got), classify(expected))
    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(got[finite], expected[finite], maxulp=maxulp)
    return np.max(abs(got[finite].view('i').astype('int64') - expected[finite].view('i').astype('int64')))


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_recip(compiled, tmp_path):
    from neuron_sim.primitives.prim_recip import emit_recip

    data = samples()
    got, = run(emit_recip, data, tmp_path if compiled else None)
    with np.errstate(all="ignore"):
        check_values(got, np.reciprocal(data))


def perturbed(op, direction, ulps=400):
    def seed(cx, data):
        result = cx.binary(op, data)
        factor = cx.binary("fill", data, 1. + direction * ulps * (2.**-23 if direction > 0 else 2.**-24))
        cx.issue("mul", result, result, factor)
        cx.release(factor)
        return result
    return seed


@pytest.mark.simulator
@pytest.mark.parametrize("direction", [-1, 1])
def test_recip_newton(direction):
    from neuron_sim.primitives.prim_recip import emit_recip

    data = np.ones((128, 1, 2, 3), 'f')
    seed = perturbed("recip_lut", direction)
    raw, refined = run(lambda cx, src: (emit_recip(cx, src, seed=seed, steps=0),
                                        emit_recip(cx, src, seed=seed)), data)
    np.testing.assert_array_equal(raw.view('i') - data.view('i'), direction * 400)
    check_values(refined, data, 1)


def guarded(cx, src):
    from neuron_sim.primitives.prim_recip import emit_recip_or

    numerator, denominator, fill = (src.cols(index) for index in range(3))
    mask = cx.binary("lt", numerator, 0.)
    selected = emit_recip_or(cx, denominator, mask, fill)
    return mask, selected


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_guarded(compiled, tmp_path):
    data = np.resize(np.array([1, np.nan, 27, -2, 4, 17, 3, 0, -8, -1, -2, 32], 'f'), (128, 2, 2, 3))
    with np.errstate(all="raise"):
        mask, selected = run(guarded, data, tmp_path if compiled else None)
    expected = data[..., :1] < 0
    np.testing.assert_array_equal(mask, expected)
    with np.errstate(all="ignore"):
        check_values(selected, np.where(expected, 1 / data[..., 1:2], data[..., 2:]))


def divide(cx, src):
    from neuron_sim.primitives.prim_recip import emit_div

    return emit_div(cx, src.cols(0), src.cols(1))


@pytest.mark.compiled
def test_div(tmp_path):
    data = np.random.default_rng(5).uniform(.25, 8, (128, 2, 3, 2)).astype('f')
    smallest = np.finfo('f').smallest_subnormal
    data[0, 0] = [[smallest, -smallest], [0., smallest], [1., -0.]]
    with np.errstate(all="ignore"):
        got, = run(divide, data, tmp_path)
        check_values(got, data[..., :1] / data[..., 1:])


@pytest.mark.simulator
def test_unknown():
    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    dst = cx.temp(1, 1)
    with pytest.raises(ValueError, match="unknown tile operation"):
        cx.issue("typo", dst, dst, dst)
    with pytest.raises(ValueError, match="unknown tile operation"):
        conv.execute_ops([np.empty((128, 1, 1, 1))], [("typo", dst.ref(), dst.ref(), dst.ref())])


@pytest.mark.simulator
def test_comparison_direction():
    def compare(cx, src):
        return cx.binary("lt", src, 2.), cx.binary("ge", src, 2.)

    data = np.resize(np.array([2., 1., -3., 4., np.nan], 'f'), (128, 2, 3, 2))
    lower, upper = run(compare, data)
    np.testing.assert_array_equal(lower, data < 2.)
    np.testing.assert_array_equal(upper, data >= 2.)


def freeze(path, nenv, seed):
    if nenv < 1:
        raise ValueError('expected at least one environment')
    rows = np.arange(nenv)
    rng = np.random.default_rng(seed)
    mantissas = rng.uniform(1, 1.9, nenv).astype(np.float32)
    denominator = np.ldexp(mantissas, (rows * 37) % 73 - 36)
    denominator[1::2] *= -1
    np.savez(path, denominator=denominator, expected=np.reciprocal(denominator))


def replay(path, backend, record):
    from neuron_sim.primitives.prim_recip import emit_recip
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        denominator = packet['denominator']
        assert denominator.ndim == 1 and denominator.dtype == np.float32
        nenv = len(denominator)
        group = (nenv + 127) // 128
        port = denominator[np.arange(128 * group) % nenv].reshape(128, group, 1, 1)
        if backend == 'nki':
            with _testing.simulator_only():
                output, = run(emit_recip, port)
        elif backend == 'compiled':
            with TemporaryDirectory() as artifacts:
                output, = run(emit_recip, port, artifacts)
        else:
            raise ValueError(backend)
        assert output.shape == port.shape and output.dtype == np.float32
        actual = output.reshape(-1)[:nenv]
        expected = packet['expected']
        assert expected.shape == actual.shape and expected.dtype == np.float32
        try:
            max_ulp = check_values(actual, expected)
        except AssertionError as error:
            raise AssertionError(f'{backend} reciprocal mismatch: {error}') from error
    np.savez(record, backend=backend, actual=actual, max_ulp=max_ulp)


def run_replay(packet, backend, record):
    command = 'import runpy, sys; runpy.run_path(sys.argv[1])["replay"](*sys.argv[2:])'
    return subprocess.run([sys.executable, '-c', command, __file__, str(packet), backend, str(record)],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    packet = tmp_path / 'input.npz'
    freeze(packet, nenv, seed=80)
    with np.load(packet, allow_pickle=False) as archive:
        denominator, expected = archive['denominator'], archive['expected']
        assert denominator.shape == (nenv,)
        assert np.all((2.**-40 <= abs(denominator)) & (abs(denominator) < 2.**40))
        if nenv > 1:
            assert np.all(denominator[:-1] != denominator[1:])
            assert abs(denominator).max() / abs(denominator).min() > 1e6
    for backend in BACKENDS:
        record = tmp_path / f'{backend}.npz'
        result = run_replay(packet, backend, record)
        assert result.returncode == 0, result.stdout + result.stderr
        with np.load(record, allow_pickle=False) as saved:
            assert saved['backend'].item() == backend
            assert saved['max_ulp'].item() == check_values(saved['actual'], expected)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['fixed', 'swap'])
def test_changed_denominator(tmp_path, fault, backend):
    packet = tmp_path / 'input.npz'
    freeze(packet, 7, seed=80)
    with np.load(packet, allow_pickle=False) as archive:
        fields = dict(archive)
    denominator = fields['denominator']
    if fault == 'fixed':
        denominator[:] = denominator[0]
    else:
        denominator[[0, 2]] = denominator[[2, 0]]
    np.savez(packet, **fields)
    result = run_replay(packet, backend, tmp_path / f'{backend}.npz')
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'AssertionError: {backend} reciprocal mismatch:' in result.stderr, result.stderr
