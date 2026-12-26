"""Inline reciprocal square root and three-component normalization, simulated and as a compiled program.
"""

import numpy as np
import pytest

from tests.primitives.test_prim_recip import check_values, divide, guarded, perturbed, program, run, samples


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_rsqrt(compiled, tmp_path):
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = samples()
    got, = run(emit_rsqrt, data, tmp_path if compiled else None)
    with np.errstate(all="ignore"):
        check_values(got, 1 / np.sqrt(data))


@pytest.mark.simulator
@pytest.mark.parametrize("direction", [-1, 1])
def test_rsqrt_newton(direction):
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = np.ones((128, 1, 2, 3), 'f')
    seed = perturbed("rsqrt_lut", direction)
    raw, refined = run(lambda cx, src: (emit_rsqrt(cx, src, seed=seed, steps=0),
                                        emit_rsqrt(cx, src, seed=seed, steps=1)), data)
    np.testing.assert_array_equal(raw.view('i') - data.view('i'), direction * 400)
    check_values(refined, data, 1)


@pytest.mark.simulator
def test_rsqrt_second_step():
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = np.ones((128, 1, 1, 1), 'f')
    seed = perturbed("rsqrt_lut", 1, 40000)
    once, twice = run(lambda cx, src: (emit_rsqrt(cx, src, seed=seed, steps=1),
                                       emit_rsqrt(cx, src, seed=seed)), data)
    assert np.all(data.view('i') - once.view('i') > 100)
    check_values(twice, data, 1)


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_normalize(compiled, tmp_path):
    from neuron_sim.primitives.prim_rsqrt import emit_normalize3

    data = np.random.default_rng(951).normal(size=(128, 2, 5, 3)).astype('f')
    data[0, 0] = [[0, 0, 0], [0, 1e-18, 0], [0, 0, 1e-15], [-1e30, 0, 2e30], [3, np.nan, 4]]
    data[0, 1, 0] = [0., np.nextafter(np.float32(1e-15), np.float32(0)), 0.]
    with np.errstate(all="ignore"):
        unit, length = run(emit_normalize3, data, tmp_path if compiled else None)
        expected = np.sqrt(np.sum(data * data, axis=-1, keepdims=True))
        tiny = expected < 1e-15
        check_values(length, expected)
        check_values(unit, np.where(tiny, np.array([1, 0, 0], 'f'), data / np.where(tiny, 1., expected)))


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_independence(nenv):
    from neuron_sim.primitives.prim_recip import emit_recip
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    rng = np.random.default_rng(991)
    real = rng.uniform(.1, 20, size=(nenv, 3, 2)).astype('f')

    def padded():
        packed = rng.uniform(-10, 10, (256, 3, 2)).astype('f')
        packed[:nenv] = real
        return packed.reshape(128, 2, 3, 2)

    def both(cx, src):
        return emit_rsqrt(cx, src), emit_recip(cx, src)

    for left, right, ref in zip(run(both, padded()), run(both, padded()), (1 / np.sqrt(real), 1 / real), strict=True):
        selected = left.reshape(256, 3, 2)[:nenv]
        np.testing.assert_array_equal(selected, right.reshape(256, 3, 2)[:nenv])
        check_values(selected, ref)


@pytest.mark.simulator
@pytest.mark.parametrize("group", [1, 4])
def test_accounting(group):
    from neuron_sim.primitives.prim_recip import emit_recip
    from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
    from neuron_sim.runtime import conv

    for emit, vector, scalar, gpsimd, dma, peak in ((emit_recip, 9, 3, 0, 2, 60), (emit_rsqrt, 12, 3, 1, 2, 60),
                                                    (guarded, 14, 3, 0, 3, 36), (divide, 16, 4, 0, 2, 36),
                                                    (emit_normalize3, 33, 3, 1, 3, 40)):
        _, cx = program(emit, (128, group, 1, 3))
        assert cx.instructions == dict(Tensor=0, Vector=vector, Scalar=scalar, GpSimd=gpsimd, DMA=dma)
        assert cx.peak == group * peak <= conv.CAPACITY
    cx = conv.Context(group)
    src = cx.temp(1, conv.CAPACITY // (8 * group))
    with pytest.raises(conv.CapacityError):
        emit_rsqrt(cx, src)
