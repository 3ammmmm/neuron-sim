"""Closed-form checks for the symmetric SPH pair pressure force, then the kernel against the reference.

The simulator cases cover runtime pair data, exact inactive lanes and physical batch boundaries.
The compiled cases check physical launches against fresh reference forces.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_density.reference import run as sph_density
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force as numpy_ref
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure

READS = ("mass", "density", "pressure", "grad_i", "valid", "pair_valid")
PAIR = (128, 1, 2, 1)


def check_forces(actual, expected_i):
    np.testing.assert_array_equal(actual, np.stack((expected_i, -expected_i), axis=1), strict=True)
    np.testing.assert_array_equal(actual.sum(axis=1), np.zeros_like(expected_i), strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "pressure, expected_i",
    [
        pytest.param([8, -8], [-9, 18, -4.5], id="mixed"),
        pytest.param([0, 8], [-3, 6, -1.5], id="second-only"),
        pytest.param([-4, 0], [6, -12, 3], id="tension"),
        pytest.param([4, -16], [0, 0, 0], id="cancellation"),
    ],
)
def test_reference_closed_form(dtype, pressure, expected_i):
    actual = sph_pair_pressure_force(
        [[2, 3]], np.array([[2, 4]], dtype), [pressure], [[1, -2, 0.5]], [[True, True]], [True]
    )
    check_forces(actual, np.array([expected_i], dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_exchange(dtype):
    mass = np.array([[3, 5]], dtype)
    density = np.array([[8, 2]], dtype)
    pressure = np.array([[16, -3]], dtype)
    gradient = np.array([[2, -1, 4]], dtype)
    valid = np.ones_like(mass, bool)
    original = sph_pair_pressure_force(mass, density, pressure, gradient, valid, [True])
    swapped = sph_pair_pressure_force(
        mass[:, ::-1], density[:, ::-1], pressure[:, ::-1], -gradient, valid[:, ::-1], [True]
    )
    check_forces(original, np.array([[15, -7.5, 30]], dtype))
    np.testing.assert_array_equal(swapped, original[:, ::-1], strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("endpoint", [0, 1])
def test_unusable_density(dtype, endpoint):
    bad = [0, -1, np.nan, np.inf, -np.inf, np.finfo(dtype).tiny, np.finfo(dtype).max]
    density = np.ones((len(bad), 2), dtype)
    density[:, endpoint] = bad
    gradient = np.ones((len(bad), 3), dtype)
    mass = np.ones_like(density)
    with np.errstate(all="raise"):
        actual = sph_pair_pressure_force(mass, density, mass, gradient, mass > 0, np.ones(len(bad), bool))
    check_forces(actual, np.zeros_like(gradient))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mass, pressure", [(2, 3), (np.inf, 0)])
def test_inactive_pairs(dtype, mass, pressure):
    valid = [[False, True], [True, False], [True, True], [True, True]]
    gradient = np.ones((4, 3), dtype)
    gradient[3] = 0
    density = np.ones((4, 2), dtype)
    with np.errstate(all="raise"):
        actual = sph_pair_pressure_force(
            np.full_like(density, mass),
            density,
            np.full_like(density, pressure),
            gradient,
            valid,
            [True, True, False, True],
        )
    check_forces(actual, np.zeros_like(gradient))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_reference_environment_isolation(dtype, nenv):
    index = np.arange(1, nenv + 1, dtype=dtype)
    mass = np.column_stack((index, np.full_like(index, 2)))
    density = np.tile(np.array([2, 4], dtype), (nenv, 1))
    pressure = np.column_stack((4 * index, np.full_like(index, -8)))
    gradient = np.column_stack((np.ones_like(index), np.full_like(index, -2), index))
    valid = np.ones_like(mass, bool)
    valid[2::5, 1] = False
    enabled = index % 4 != 0
    expected = np.zeros_like(gradient)
    for row in range(nenv):
        number = row + 1
        if number % 4 and number % 5 != 3:
            magnitude = number * (2 * number - 1)
            expected[row] = [-magnitude, 2 * magnitude, -number * magnitude]
    actual = sph_pair_pressure_force(mass, density, pressure, gradient, valid, enabled)
    check_forces(actual, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_density_pressure_chain(dtype):
    pos = np.array([[[0, 0, 0], [0.5, 0, 0]]], dtype)
    mass = np.array([[1, 2]], dtype)
    valid = np.ones_like(mass, bool)
    _, neighbors, density = sph_density(pos, mass, valid, dtype(1))
    assert 0 < density[0, 0] < density[0, 1]
    reference = density * np.array([0.5, 2], dtype)
    pressure = sph_pressure(density, reference, density, valid, eos="linear")
    assert pressure[0, 0] > 0 > pressure[0, 1]
    actual = sph_pair_pressure_force(mass, density, pressure, [[3, 0, 0]], valid, neighbors[:, 0, 1])
    check_forces(actual, np.array([[3, 0, 0]], dtype))


def _pairs(nenv):
    def repeat(values):
        return np.tile(np.array(values, np.float32), (nenv, 1))

    return dict(mass=repeat([2, 3]), density=repeat([2, 4]), pressure=repeat([8, -8]),
                grad_i=repeat([1, -2, 0.5]), valid=np.ones((nenv, 2), bool), pair_valid=np.ones(nenv, bool))


def _check(inputs, *, group=1, exact=True):
    import nki

    from neuron_sim.sph.core.sph_pair_pressure_force import kernel
    from tests.support.kernel_contract_checks import simulator_only

    expected = numpy_ref(**inputs)
    nenv = len(expected)
    with (
        simulator_only(),
        patch.object(nki, "simulate", wraps=nki.simulate) as launches,
        np.errstate(divide="raise", invalid="raise", over="raise"),
    ):
        actual = kernel.sph_pair_pressure_force(**inputs, G=group)
    assert launches.call_count == (nenv + 128 * group - 1) // (128 * group)
    assert actual.shape == (nenv, 2, 3) and actual.dtype == np.float32
    assert_array_equal(actual[:, 1], -actual[:, 0], strict=True)
    finite = np.isfinite(expected)
    assert_array_equal(np.isfinite(actual), finite)
    assert_array_equal(actual[~finite], expected[~finite])
    assert_array_equal(actual == 0, expected == 0)
    error = np.zeros_like(expected, dtype=np.float64)
    target = expected[finite].astype(np.float64)
    error[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    if exact:
        assert_array_equal(actual, expected, strict=True)
    else:
        np.testing.assert_array_max_ulp(actual, expected, maxulp=1)
    return actual


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("pressure, expected", [
    ([8, -8], [-9, 18, -4.5]),
    ([4, 16], [-12, 24, -6]),
    ([-4, -16], [12, -24, 6]),
    ([0, 8], [-3, 6, -1.5]),
    ([-4, 0], [6, -12, 3]),
    ([4, -16], [0, 0, 0]),
])
def test_kernel_closed_form(pressure, expected):
    inputs = _pairs(1)
    inputs["pressure"][0] = pressure
    assert_array_equal(_check(inputs)[0, 0], expected)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_exchange():
    inputs = _pairs(7)
    inputs["pressure"][:, 0] = np.arange(7)
    inputs["valid"][3, 0] = False
    original = _check(inputs)
    for name in ("mass", "density", "pressure", "valid"):
        inputs[name] = inputs[name][:, ::-1]
    inputs["grad_i"] *= -1
    assert_array_equal(_check(inputs), original[:, ::-1])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_density_pressure_chain():
    inputs = _pairs(1)
    inputs["mass"][:] = [1, 2]
    pos = np.array([[[0, 0, 0], [0.5, 0, 0]]], np.float32)
    _, neighbors, density = sph_density(pos, inputs["mass"], inputs["valid"], 1.)
    reference = density * np.array([0.5, 2], np.float32)
    inputs["density"] = density
    inputs["pressure"] = sph_pressure(density, reference, density, inputs["valid"], eos="linear")
    inputs["pair_valid"] = neighbors[:, 0, 1]
    inputs["grad_i"][:] = [3, 0, -3]
    assert_array_equal(_check(inputs)[:, 0], inputs["grad_i"])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("end", [0, 1])
def test_bad_density_between_live_pairs(end):
    bad = [0, -1, np.inf, -np.inf, np.nan, 2.**-75, np.finfo(np.float32).tiny, 2.**64, np.finfo(np.float32).max]
    inputs = _pairs(2 * len(bad) + 1)
    inputs["density"][1::2, end] = bad
    inputs["mass"][1::2] = np.inf
    inputs["pressure"][1::2] = np.nan
    actual = _check(inputs)
    assert_array_equal(actual[1::2], 0)
    assert_array_equal(actual[::2, 0, 0], -9)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("reason", ["first", "second", "disabled", "zero-gradient"])
def test_inactive_nonfinite_inputs(reason):
    inputs = _pairs(7)
    if reason == "zero-gradient":
        inputs["grad_i"][3] = 0
    elif reason == "disabled":
        inputs["pair_valid"][3] = False
    else:
        inputs["valid"][3, int(reason == "second")] = False
    inputs["mass"][3] = np.inf
    inputs["pressure"][3] = 0
    if reason != "zero-gradient":
        inputs["grad_i"][3] = np.nan
    assert_array_equal(_check(inputs)[3], 0)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_active_nonfinite_outputs():
    inputs = _pairs(7)
    inputs["pressure"][:3, 1] = [np.inf, -np.inf, np.nan]
    inputs["grad_i"][3, 0] = np.nan
    _check(inputs)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("exponent", [-74, -64, 63])
def test_usable_extreme_square(exponent):
    inputs = _pairs(1)
    inputs["density"][0, 0] = 2.**exponent
    inputs["pressure"][0, 0] = 2.**(2 * exponent)
    assert_array_equal(_check(inputs)[0, 0], [-3, 6, -1.5])


def _kernel_mixed(nenv):
    inputs = _pairs(nenv)
    env = np.arange(nenv)
    inputs["mass"][:, 0] = env + 1
    inputs["density"][:, 1] = 2.**(env % 4)
    inputs["pressure"][:, 0] = 4 * env - 11
    inputs["grad_i"][:, 2] = env + 0.5
    inputs["valid"][1::9, 0] = False
    inputs["valid"][3::9, 1] = False
    inputs["pair_valid"][4::9] = False
    inputs["density"][5::9, 1] = np.nan
    inputs["grad_i"][7::9] = 0
    return inputs


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv, group", [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_kernel_environment_isolation(nenv, group):
    inputs = _kernel_mixed(nenv)
    original = _check(inputs, group=group)
    inputs["mass"][-1, 1] *= 2
    changed = _check(inputs, group=group)
    assert_array_equal(changed[:-1], original[:-1])
    assert np.any(original[-1])
    assert_array_equal(changed[-1], 2 * original[-1])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_nonbinary_division():
    inputs = _pairs(7)
    inputs["mass"][:] = 1
    inputs["density"][:, 0] = 5
    inputs["pressure"][:, 0] = np.arange(1, 8)
    inputs["pressure"][:, 1] = 0
    _check(inputs, exact=False)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_resources():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_pair_pressure_force import kernel

    leaf = kernel.build()
    assert leaf.reads == ("mass", "density", "pressure", "grad_i", "valid", "pair_valid")
    assert leaf.writes == ("force",)
    assert leaf.dtypes == (np.float32,) * 4 + (np.int32,) * 2
    assert leaf.instructions["DMA"] == 7
    assert 0 < leaf.sbuf_peak <= CAPACITY


@pytest.fixture(scope="module")
def program():
    from neuron_sim.sph.core.sph_pair_pressure_force import kernel
    from tests.support import compiled

    compiler = compiled.namespace()
    leaf = kernel.build(G=1)
    assert (leaf.segment, leaf.reads, leaf.writes, leaf.G) == ("sph_pair_pressure_force", READS, ("force",), 1)
    assert leaf.shapes == (PAIR, PAIR, PAIR, (128, 1, 1, 3), PAIR, (128, 1, 1, 1))
    assert leaf.dtypes == (np.float32,) * 4 + (np.int32,) * 2
    report = leaf.compile()
    size = Path(report["neff"]).stat().st_size
    assert size > 0
    return leaf, compiler["compile_trn2"]


def _compiled_mixed(nenv, end=0):
    env = np.arange(nenv, dtype=np.float32)
    data = SimpleNamespace(
        nenv=nenv,
        mass=np.column_stack((1 + env / 128, 3 + env / 64)),
        density=np.column_stack((2 + env % 3, 5 + env % 4)),
        pressure=np.column_stack((8 + env, -8 - env)),
        grad_i=np.column_stack((1 + env / 32, -2 - env / 64, .5 + env / 16)),
        valid=np.ones((nenv, 2), bool),
        pair_valid=np.ones(nenv, bool),
    )
    data.pair_valid[1::12] = False
    data.density[3::12, end] = 0
    data.density[5::12, end] = 2.**64
    data.grad_i[7::12] = 0
    data.valid[9::12, end] = False
    data.density[11::12, end] = np.nan
    data.pressure[1::2] = np.nan
    data.mass[1::2] = np.inf
    return data


def _compare(force, expected, label):
    assert force.shape == expected.shape and force.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    assert_array_equal(np.isfinite(force), finite)
    assert_array_equal(force[~finite], expected[~finite])
    assert_array_equal(force == 0, expected == 0)
    assert_array_equal(force[:, 1], -force[:, 0])
    error = np.zeros(expected.shape, np.float64)
    target = expected[finite].astype(np.float64)
    error[finite] = np.abs(force[finite] - target) / (1 + np.abs(target))
    worst = np.unravel_index(error.argmax(), error.shape)
    summary = (f"E={len(force)} {label} max_scaled={error[worst]:.9g} "
               f"env={worst[0]} end={worst[1]} axis={worst[2]}")
    assert error[worst] <= 16 * np.finfo(np.float32).eps, summary


@pytest.fixture
def launch(program, tmp_path):
    leaf, compile_trn2 = program

    def run(label, data):
        sources = tuple(getattr(data, name) for name in READS)
        expected = numpy_ref(*sources)
        chunks = []
        for start, args in zip(range(0, data.nenv, 128), leaf.batches(data), strict=True):
            rows = min(128, data.nenv - start)
            indices = np.pad(np.arange(start, start + rows), (0, 128 - rows))
            for tile, source, shape, dtype in zip(args, sources, leaf.shapes, leaf.dtypes, strict=True):
                assert_array_equal(tile, source[indices].astype(dtype).reshape(shape), strict=True)
            folder = tmp_path / f"{label}-{start}"
            folder.mkdir()
            neff, output = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff) == folder / "kernel.neff"
            size = Path(neff).stat().st_size
            assert size > 0
            log = (folder / "log-neuron-cc.txt").read_text()
            assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
            records = folder / "sg00"
            for name, tile in zip(READS, args, strict=True):
                assert_array_equal(np.load(records / f"{name}.npy"), tile, strict=True)
            assert_array_equal(np.load(records / "output_0-birsim.npy"), output, strict=True)
            assert output.shape == (128, 1, 2, 3) and output.dtype == np.float32
            chunks.append(output[:rows, 0])
            if rows < 128:
                assert_array_equal(output[rows:, 0], np.broadcast_to(chunks[0][0], (128 - rows, 2, 3)))
        force = np.concatenate(chunks)
        _compare(force, expected, label)
        return force

    return run


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("field,end", [("density", 0), ("density", 1), ("valid", 0), ("valid", 1)])
def test_rebind_and_exchange(launch, nenv, field, end):
    data = _compiled_mixed(nenv, end)
    original = launch("A", data)
    assert np.all(original[-1] != 0)
    values = getattr(data, field)
    saved = values[-1, end]
    values[-1, end] = saved * 1.125 if field == "density" else False
    changed = launch("B", data)
    assert_array_equal(changed[:-1], original[:-1])
    assert np.all(changed[-1] != original[-1])
    values[-1, end] = saved
    assert_array_equal(launch("restored", data), original)
    for name in ("mass", "density", "pressure", "valid"):
        endpoints = getattr(data, name)
        endpoints[-1] = endpoints[-1, ::-1].copy()
    data.grad_i[-1] *= -1
    exchanged = launch("exchanged", data)
    assert_array_equal(exchanged[:-1], original[:-1])
    assert_array_equal(exchanged[-1], original[-1, ::-1])


@pytest.mark.compiled
def test_nonfinite_and_gradient_reversal(launch):
    data = _compiled_mixed(7)
    data.pressure[0, 0] = np.inf
    data.pressure[2, 1] = -np.inf
    data.grad_i[4, 1] = np.nan
    original = launch("nonfinite", data)
    data.grad_i *= -1
    assert_array_equal(launch("reversed", data), -original)
