"""Elementwise trigonometry and exp in the NKI simulator and as a trn2 compiled program.
"""

from itertools import product

import numpy as np
import pytest

from tests.primitives.test_prim_recip import program, run


def atan_pair(cx, source):
    from neuron_sim.primitives import prim_trig as trig

    return trig.emit_atan2(cx, source.cols(0), source.cols(1))


def samples(emit):
    from neuron_sim.primitives import prim_trig as trig

    rng = np.random.default_rng(15)
    edges = np.array([0., -0., np.pi / 4, np.pi / 2, np.pi, 2 * np.pi, 256, 65536, 1e6, 1e10, 1e20,
                      np.finfo('f').max, 1., 2**-12, 2**-126, 2**-149, 80., 88.72284, 103.97208], 'f')
    edges = np.concatenate([edges, -edges])
    with np.errstate(over='ignore'):
        edges = np.concatenate([edges, np.nextafter(edges, np.float32(np.inf)),
                                np.nextafter(edges, np.float32(-np.inf)), [np.inf, -np.inf, np.nan]]).astype('f')
    if emit == atan_pair:
        pairs = list(product([0., -0., 3., -5., np.inf, -np.inf, np.nan, 2**-149, np.finfo('f').max], repeat=2))
        data = rng.normal(size=(128 * 6, 2)).astype('f')
        data[:len(pairs)] = pairs
        return data.reshape(128, 2, 3, 2)
    data = rng.uniform(-1.2, 1.2, size=128 * 12).astype('f')
    if emit == trig.emit_sincos:
        data[128:] = rng.integers(0, 2**32, size=data.size - 128, dtype='I').view('f')
    elif emit == trig.emit_exp:
        data[128:] *= 90
    data[:edges.size] = edges
    return data.reshape(128, 2, 3, 2)


def compare(got, expected, exponential=False):
    for category in (np.isnan, np.isposinf, np.isneginf, np.isfinite):
        np.testing.assert_array_equal(category(got), category(expected))
    zero = expected == 0
    np.testing.assert_array_equal(got[zero].view('I'), expected[zero].view('I'))
    finite = np.isfinite(expected)
    actual, reference = got[finite], expected[finite]
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(reference))
    if exponential:
        np.testing.assert_array_equal(actual == 0, reference == 0)
        np.testing.assert_array_max_ulp(actual, reference, maxulp=400)
    else:
        error = np.abs(actual - reference).max()
        assert error <= 1e-6


@pytest.mark.simulator
@pytest.mark.parametrize('emit', ['emit_sincos', 'atan_pair', 'emit_acos', 'emit_exp'])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_values(emit, compiled, tmp_path):
    import nki

    from neuron_sim.primitives import prim_trig as trig

    emit = atan_pair if emit == 'atan_pair' else getattr(trig, emit)
    data = samples(emit)
    with np.errstate(all='ignore'):
        if emit == trig.emit_sincos and not compiled:
            got = nki.simulate(trig.build(G=2, rows=3, width=2).function)(data)
        else:
            got = run(emit, data, tmp_path if compiled else None)
        if emit == trig.emit_sincos:
            expected = np.sin(data), np.cos(data)
        elif emit == atan_pair:
            expected = (np.arctan2(data[..., :1], data[..., 1:]),)
        elif emit == trig.emit_acos:
            expected = (np.arccos(np.clip(data, -1, 1)),)
        else:
            expected = (np.exp(data),)
    for output, reference in zip(got, expected, strict=True):
        compare(output, reference, emit == trig.emit_exp)


def chain(cx, x):
    from neuron_sim.primitives import prim_trig as trig

    sine, cosine = trig.emit_sincos(cx, x)
    phase = trig.emit_atan2(cx, sine, cosine)
    angle = trig.emit_acos(cx, cosine)
    weight = trig.emit_exp(cx, sine)
    return sine, cosine, phase, angle, weight, cx.binary('copy', x)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_chain_padding(nenv):
    import nki

    real = np.linspace(-1.7, 2.9, nenv, dtype='f')
    kernel, _ = program(chain, (128, 1, 1, 1))
    expected = np.sin(real), np.cos(real), real, abs(real), np.exp(np.sin(real)), real
    batches = (nenv + 127) // 128
    baseline = None
    for fill in (0., np.nan):
        data = np.full(128 * batches, fill, 'f')
        data[:nenv] = real
        chunks = [nki.simulate(kernel)(part.reshape(128, 1, 1, 1)) for part in np.split(data, batches)]
        outputs = [np.concatenate(parts).ravel()[:nenv] for parts in zip(*chunks, strict=True)]
        for index, (actual, reference) in enumerate(zip(outputs, expected, strict=True)):
            np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=2e-6)
            if baseline is not None:
                np.testing.assert_array_equal(actual.view('I'), baseline[index].view('I'))
        baseline = outputs


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 4])
def test_resources(group):
    from neuron_sim.primitives import prim_trig as trig
    from neuron_sim.runtime import conv

    for emit in (trig.emit_sincos, trig.emit_atan2, trig.emit_acos, trig.emit_exp):
        cx = conv.Context(group)
        args = [cx.temp(1, 1) for _ in range(2 if emit == trig.emit_atan2 else 1)]
        result = emit(cx, *args)
        tiles = [*args, *(result if isinstance(result, tuple) else (result,))]
        assert len({tile.slot for tile in tiles}) == len(tiles)
        assert cx.live == 4 * group * len(tiles)
        assert cx.peak == 4 * group * len(cx.shapes) <= conv.CAPACITY
        for tile in tiles:
            cx.release(tile)
        assert not cx.live
    cx = conv.Context(group)
    with pytest.raises(conv.CapacityError):
        trig.emit_sincos(cx, cx.temp(1, conv.CAPACITY // (4 * group)))
