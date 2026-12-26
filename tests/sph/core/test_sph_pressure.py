"""Analytic samples for the linear SPH pressure reference, then launch checks for its kernel.

The compiled cases verify the signed pressure output in the trn2 compiler simulation.
"""

from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_pressure.reference import sph_pressure
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure as numpy_ref


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "density, reference, coefficient, expected",
    [
        pytest.param(1000, 1000, 12, 0, id="equilibrium"),
        pytest.param(1003, 1000, 12, 36, id="compression"),
        pytest.param(997, 1000, 12, -36, id="rarefaction"),
        pytest.param(0, 8, 0.25, -2, id="zero-density"),
        pytest.param(9, 8, 0, 0, id="zero-coefficient"),
    ],
)
def test_reference_linear_pressure(dtype, density, reference, coefficient, expected):
    actual = sph_pressure(
        np.array([[density]], dtype), dtype(reference), dtype(coefficient), np.array([[True]]), eos="linear"
    )
    np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_mixed_materials(dtype):
    density = np.array([[1.1, 1.1, 1.1], [1.2, 1.2, 1.2]], dtype)
    reference = np.array([1.05, 1.05, 1.3], dtype)
    coefficient = np.array([3.7, 2.3, 2.3], dtype)
    expected = np.empty_like(density)
    for row, particle in np.ndindex(density.shape):
        rho = Fraction(float(density[row, particle]))
        rest = Fraction(float(reference[particle]))
        scale = Fraction(float(coefficient[particle]))
        expected[row, particle] = float(scale * rho - scale * rest)
    actual = sph_pressure(density, reference, coefficient, np.ones_like(density, bool), eos="linear")
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_reference_environment_isolation(dtype, nenv):
    env = np.arange(nenv)[:, None]
    particle = np.arange(4)
    density = (500 + 2 * env + particle).astype(dtype)
    reference = (504 + env + 2 * particle).astype(dtype)
    coefficient = (1 + env + 3 * particle).astype(dtype) / 8
    valid = (env + particle) % 3 != 1
    expected = np.zeros_like(density)
    for row, slot in np.ndindex(density.shape):
        if valid[row, slot]:
            expected[row, slot] = (row - slot - 4) * (1 + row + 3 * slot) / 8
    order = np.arange(nenv)[::-1]
    actual = sph_pressure(density[order], reference[order], coefficient[order], valid[order], eos="linear")
    np.testing.assert_array_equal(actual, expected[order], strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_invalid_padding(dtype):
    density = np.array([[np.inf, 3, np.nan, 4]], dtype)
    reference = np.array([np.inf, 3, 1, 5], dtype)
    coefficient = np.array([1, np.inf, np.nan, 2], dtype)
    with np.errstate(invalid="raise"):
        actual = sph_pressure(density, reference, coefficient, np.array([False, False, False, True]), eos="linear")
    np.testing.assert_array_equal(actual, np.array([[0, 0, 0, -2]], dtype), strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_particles(dtype):
    density = np.empty((7, 0), dtype)
    actual = sph_pressure(density, dtype(1), dtype(2), np.empty_like(density, bool), eos="linear")
    np.testing.assert_array_equal(actual, density, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_explicit_equation_of_state(dtype):
    args = (np.ones((1, 1), dtype), dtype(1), dtype(2), np.array([[True]]))
    with pytest.raises(TypeError, match="eos"):
        sph_pressure(*args)
    with pytest.raises(ValueError, match="unknown"):
        sph_pressure(*args, eos="unknown")


def _check(density, reference, coefficient, valid, expected):
    import nki

    from neuron_sim.sph.core.sph_pressure import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = density, reference, coefficient, valid
    expected = np.asarray(expected, np.float32)
    np.testing.assert_array_equal(numpy_ref(*args, eos="linear"), expected, strict=True)
    witness = simulator_only() if density.size else nullcontext()
    with witness, patch.object(nki, "simulate", wraps=nki.simulate) as simulate:
        actual = kernel.sph_pressure(*args, eos="linear")
    assert simulate.call_count == ((len(density) + 127) // 128 if density.size else 0)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[~np.broadcast_to(valid, density.shape)], 0)


@pytest.mark.simulator
@pytest.mark.parametrize(
    "density, reference, coefficient, expected",
    [
        pytest.param(1000, 1000, 12, 0, id="equilibrium"),
        pytest.param(1003, 1000, 12, 36, id="compression"),
        pytest.param(997, 1000, 12, -36, id="rarefaction"),
        pytest.param(0, 8, 0.25, -2, id="zero-density"),
        pytest.param(9, 8, 0, 0, id="zero-coefficient"),
    ],
)
def test_kernel_linear_pressure(density, reference, coefficient, expected):
    _check(np.array([[density]], np.float32), reference, coefficient, True, [[expected]])


@pytest.mark.simulator
def test_kernel_mixed_materials():
    density = np.array([[1.1, 1.1, 1.1], [1.2, 1.2, 1.2]], np.float32)
    reference = np.array([1.05, 1.05, 1.3], np.float32)
    coefficient = np.array([3.7, 2.3, 2.3], np.float32)
    expected = np.empty_like(density)
    for row, particle in np.ndindex(density.shape):
        rho = Fraction(float(density[row, particle]))
        rest = Fraction(float(reference[particle]))
        scale = Fraction(float(coefficient[particle]))
        expected[row, particle] = float(scale * rho - scale * rest)
    _check(density, reference, coefficient, np.ones_like(density, bool), expected)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_kernel_environment_isolation(nenv):
    env = np.arange(nenv)[:, None]
    particle = np.arange(4)
    density = (500 + 2 * env + particle).astype(np.float32)
    reference = (504 + env + 2 * particle).astype(np.float32)
    coefficient = (1 + env + 3 * particle).astype(np.float32) / 8
    valid = (env + particle) % 3 != 1
    expected = np.zeros_like(density)
    for row, slot in np.ndindex(density.shape):
        if valid[row, slot]:
            expected[row, slot] = (row - slot - 4) * (1 + row + 3 * slot) / 8
    order = np.arange(nenv)[::-1]
    _check(density[order], reference[order], coefficient[order], valid[order], expected[order])


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_kernel_broadcast_materials(nenv):
    env = np.arange(nenv, dtype=np.float32)[:, None]
    density = np.full((nenv, 3), 10, np.float32)
    reference = 8 + env
    coefficient = np.array([[2, 0, 4]], np.float32)
    valid = env % 2 == 0
    expected = np.zeros_like(density)
    for row in range(0, nenv, 2):
        expected[row] = (4 - 2 * row, 0, 8 - 4 * row)
    _check(density, reference, coefficient, valid, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_all_invalid(nenv):
    density = np.full((nenv, 5), np.nan, np.float32)
    _check(density, np.inf, np.nan, False, np.zeros_like(density))


@pytest.mark.simulator
def test_kernel_invalid_padding():
    density = np.array([[np.inf, 3, np.nan, 4]], np.float32)
    reference = np.array([np.inf, 3, 1, 5], np.float32)
    coefficient = np.array([1, np.inf, np.nan, 2], np.float32)
    with np.errstate(invalid="raise"):
        _check(density, reference, coefficient, np.array([False, False, False, True]), [[0, 0, 0, -2]])


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(7, 0), (0, 3)])
def test_empty(shape):
    density = np.empty(shape, np.float32)
    _check(density, 1., 2., True, density)


@pytest.mark.simulator
def test_kernel_explicit_equation_of_state():
    from neuron_sim.sph.core.sph_pressure import kernel

    args = np.ones((1, 1), np.float32), 1., 2., True
    with pytest.raises(TypeError, match="eos"):
        kernel.sph_pressure(*args)
    with pytest.raises(ValueError, match="unknown"):
        kernel.sph_pressure(*args, eos="unknown")


@pytest.mark.simulator
def test_kernel_resources():
    from neuron_sim.sph.core.sph_pressure import kernel

    leaf = kernel.build(4)
    assert leaf.shapes == ((128, 1, 4, 1),) * 4
    assert leaf.dtypes == (np.float32, np.float32, np.float32, np.int32)
    assert leaf.instructions == {"Tensor": 0, "Vector": 8, "Scalar": 0, "GpSimd": 0, "DMA": 5}
    assert leaf.sbuf_peak == 96


PARTICLES = 4
TILE = (128, 1, PARTICLES, 1)
READS = ("density", "reference_density", "pressure_coefficient", "valid")


@pytest.fixture(scope="module")
def program():
    from neuron_sim.sph.core.sph_pressure import kernel
    from tests.support import compiled

    compiler = compiled.namespace()
    leaf = kernel.build(PARTICLES)
    assert (leaf.segment, leaf.reads, leaf.writes, leaf.G) == ("sph_pressure", READS, ("pressure",), 1)
    assert leaf.shapes == (TILE,) * 4
    assert leaf.dtypes == (np.float32, np.float32, np.float32, np.int32)
    report = leaf.compile()
    assert Path(report["neff"]).stat().st_size > 0
    return leaf, compiler["compile_trn2"]


@pytest.fixture(params=[1, 7, 129])
def data(request):
    env = np.arange(request.param, dtype=np.float32)[:, None]
    reference = 500 + 2 * env + np.array([1, 6, 8, 9], np.float32)
    return SimpleNamespace(
        nenv=len(env),
        density=reference + np.array([4, -3, 0, 7], np.float32),
        reference_density=reference,
        pressure_coefficient=env / 8 + np.array([1.5, 3, 2, 4], np.float32),
        valid=np.ones_like(reference, bool),
    )


@pytest.fixture
def launch(program, tmp_path):
    leaf, compile_trn2 = program

    def run(label, data):
        inputs = tuple(getattr(data, name) for name in READS)
        expected = numpy_ref(*inputs, eos="linear")
        chunks = []
        for batch, args in enumerate(leaf.batches(data)):
            start = batch * 128
            rows = min(128, data.nenv - start)
            indices = np.zeros(128, dtype=int)
            indices[:rows] = np.arange(start, start + rows)
            for actual, source, dtype in zip(args, inputs, leaf.dtypes, strict=True):
                np.testing.assert_array_equal(actual, source[indices].astype(dtype).reshape(TILE), strict=True)
            folder = tmp_path / f"{label}-{batch}"
            folder.mkdir()
            neff, output = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff) == folder / "kernel.neff"
            size = Path(neff).stat().st_size
            assert size > 0
            log = (folder / "log-neuron-cc.txt").read_text()
            assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
            np.testing.assert_array_equal(output, expected[indices].reshape(TILE), strict=True)
            chunks.append(output.reshape(128, PARTICLES)[:rows])
        assert len(chunks) == (data.nenv + 127) // 128
        pressure = np.concatenate(chunks)
        np.testing.assert_array_equal(pressure, expected, strict=True)
        np.testing.assert_array_equal(pressure[~data.valid], 0)
        return pressure

    return run


@pytest.mark.compiled
def test_rebind_one_input_at_a_time(data, launch):
    initial = launch("mixed", data)
    assert np.all(initial[:, 0] > 0) and np.all(initial[:, 1] < 0) and np.all(initial[:, 2] == 0)
    data.density[:, 0] -= 8
    launch("density", data)
    data.reference_density[:, 1] -= 5
    launch("reference", data)
    data.pressure_coefficient[:, 3] *= 2
    launch("coefficient", data)
    data.valid[:, 0] = False
    data.valid[::2, 3] = False
    launch("valid", data)
    data.valid[:] = True
    launch("restored", data)


@pytest.mark.compiled
def test_neighbor_material_swap(data, launch):
    before = launch("before", data)
    for material in (data.reference_density, data.pressure_coefficient):
        material[:, :2] = material[:, [1, 0]]
    swapped = launch("swapped", data)
    assert np.all(swapped[:, :2] != before[:, :2])
    np.testing.assert_array_equal(swapped[:, 2:], before[:, 2:])
    if data.nenv == 129:
        data.reference_density[128, 0] += 9
        data.pressure_coefficient[128, 1] *= 3
        data.valid[128, 3] = False
        tail = launch("tail", data)
        np.testing.assert_array_equal(tail[:128], swapped[:128])
        assert np.all(tail[128, [0, 1, 3]] != swapped[128, [0, 1, 3]])


@pytest.mark.compiled
def test_invalid_slots(data, launch):
    data.valid[:] = (np.arange(data.nenv)[:, None] + np.arange(PARTICLES)) % 3 != 0
    data.density[~data.valid] = np.nan
    data.reference_density[~data.valid] = np.inf
    data.pressure_coefficient[~data.valid] = np.nan
    launch("poison", data)
    data.valid[:] = False
    launch("all-invalid", data)


@pytest.mark.compiled
def test_compiled_broadcast_materials(data, launch):
    shape = data.density.shape
    reference = data.reference_density[:, :1]
    coefficient = np.array([0, 2.3, 3.7, 0.25], np.float32)
    valid = np.arange(data.nenv)[:, None] % 3 != 1
    expected = numpy_ref(data.density, reference, coefficient, valid, eos="linear")
    data.reference_density = np.broadcast_to(reference, shape)
    data.pressure_coefficient = np.broadcast_to(coefficient, shape)
    data.valid = np.broadcast_to(valid, shape)
    np.testing.assert_array_equal(launch("broadcast", data), expected, strict=True)
