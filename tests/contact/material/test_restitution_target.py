"""Normal restitution targets: the standalone kernel through trn2 compiler simulation and the NKI simulator, and the
reference against exact two-body impulses.
"""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.contact.material.restitution_target.reference import restitution_target
from neuron_sim.contact.material.restitution_target.reference import restitution_target as numpy_ref

DTYPES = pytest.mark.parametrize("dtype", [np.float64, np.float32])


@pytest.fixture
def compiler(monkeypatch):
    from tests.support import compiled

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    monkeypatch.setenv("NKI_LNC1_SHARED_HBM", "0")
    module = compiled.fresh()
    return module


def _inputs(nenv, nslot, phase=0):
    index = np.arange(nenv * nslot).reshape(nenv, nslot)[::-1] + phase
    velocity = -(index + 1).astype(np.float32)
    velocity[index % 7 == 2] *= -1
    velocity[index % 11 == 4] = 0
    return SimpleNamespace(nenv=nenv, normal_velocity=velocity,
                           restitution=(index % 9 + 1).astype(np.float32) / 10,
                           valid=index % 5 != 1, enabled=index % 3 != 2)


def _compiled_check(compiler, folder, leaf, data):
    from neuron_sim.contact.material.restitution_target import kernel

    expected = numpy_ref(data.normal_velocity, data.restitution, data.valid, data.enabled)
    shape = (128, 1, expected.shape[1])
    assert (leaf.segment, leaf.reads, leaf.writes) == (kernel.BINDING.segment, kernel.BINDING.reads,
                                                       kernel.BINDING.writes)
    assert leaf.shapes == (shape,) * 4
    assert leaf.dtypes == (np.float32, np.float32, np.int32, np.int32)
    chunks = []
    for batch, args in enumerate(leaf.batches(data)):
        start = batch * 128
        count = min(128, data.nenv - start)
        args[2][count:] = 0
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, output = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        assert Path(neff).parent == artifacts and Path(neff).stat().st_size > 0
        physical = np.zeros(shape, np.float32)
        physical[:count, 0] = expected[start:start + count]
        np.testing.assert_array_equal(output, physical, strict=True)
        chunks.append(output[:count, 0])
    actual = np.concatenate(chunks)
    np.testing.assert_array_equal(actual, expected, strict=True)
    return actual


@pytest.mark.compiled
@pytest.mark.parametrize("slots", [(1, 5), (5, 1)])
def test_reverse_builds(compiler, tmp_path, slots):
    from neuron_sim.contact.material.restitution_target import kernel

    layouts = [(nenv, nslot) for nenv in (1, 7, 129) for nslot in slots]
    for phase, order in enumerate((layouts, layouts[::-1])):
        builds = [(kernel.build(nslot=nslot), _inputs(nenv, nslot, phase * 13)) for nenv, nslot in order]
        for index, (leaf, data) in enumerate(builds):
            _compiled_check(compiler, tmp_path / f"{phase}-{index}", leaf, data)


@pytest.mark.compiled
@pytest.mark.parametrize("field,value", [
    ("restitution", .75), ("normal_velocity", 1), ("enabled", False), ("valid", False),
])
def test_tail_single_change(compiler, tmp_path, field, value):
    from neuron_sim.contact.material.restitution_target import kernel

    leaf = kernel.build(nslot=5)
    data = _inputs(129, 5)
    before = _compiled_check(compiler, tmp_path / "before", leaf, data)
    getattr(data, field)[-1, 0] = value
    after = _compiled_check(compiler, tmp_path / "after", leaf, data)
    changed = np.zeros_like(before, dtype=bool)
    changed[-1, 0] = True
    np.testing.assert_array_equal(before != after, changed, strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize("speed,ratio", [(-3.1, .37), (-1e-20, 1)])
def test_compiled_two_body_impulse(compiler, tmp_path, speed, ratio):
    from neuron_sim.contact.material.restitution_target import kernel

    data = _inputs(1, 1)
    data.normal_velocity.fill(speed)
    data.restitution.fill(ratio)
    relative = Fraction(data.normal_velocity.item())
    coefficient = Fraction(data.restitution.item())
    impulse = -(1 + coefficient) * relative / (Fraction(1, 3) + Fraction(1, 8))
    first, second = -impulse / 3, relative + impulse / 8
    assert 3 * first + 8 * second == 8 * relative
    actual = _compiled_check(compiler, tmp_path, kernel.build(nslot=1), data)
    np.testing.assert_array_equal(actual, np.array([[float(second - first)]], np.float32), strict=True)


def _kernel_check(velocity, ratio, valid, enabled=True, *, group=1):
    from neuron_sim.contact.material.restitution_target import kernel
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref(velocity, ratio, valid, enabled)
    with _testing.simulator_only():
        actual = kernel.restitution_target(velocity, ratio, valid, enabled, G=group)
    np.testing.assert_array_equal(actual, expected, strict=True)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize("speed,ratio,valid,enabled,expected", [
    pytest.param(-4, 0, True, True, 0, id="inelastic"),
    pytest.param(-4, 1, True, True, 4, id="elastic"),
    pytest.param(-3, .25, True, True, .75, id="closing"),
    pytest.param(-1e-20, 1, True, True, 1e-20, id="slow-closing"),
    pytest.param(0, 1, True, True, 0, id="stationary"),
    pytest.param(3, .25, True, True, 0, id="separating"),
    pytest.param(-2, 1, False, True, 0, id="invalid"),
    pytest.param(-2, 1, True, False, 0, id="disabled"),
])
def test_kernel_single_slot(speed, ratio, valid, enabled, expected):
    actual = _kernel_check(np.array([[speed]], np.float32), np.float32(ratio), np.array([[valid]]), enabled)
    np.testing.assert_array_equal(actual, np.array([[expected]], np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize("mass1,mass2,speed1,speed2,coefficient", [
    (2, 5, 3, -1, 0), (7, 1, -2, -5, 1), (3, 8, 4.3, 1.2, .37), (1, 4, .8, -2.7, .63),
])
def test_kernel_two_body_impulse(mass1, mass2, speed1, speed2, coefficient):
    velocity = np.array([[np.float32(speed2) - np.float32(speed1)]], np.float32)
    ratio = np.array([[coefficient]], np.float32)
    relative = Fraction(velocity.item())
    impulse = -(1 + Fraction(ratio.item())) * relative / (Fraction(1, mass1) + Fraction(1, mass2))
    after1 = -impulse / mass1
    after2 = relative + impulse / mass2
    assert mass1 * after1 + mass2 * after2 == mass2 * relative
    actual = _kernel_check(velocity, ratio, np.ones_like(velocity, bool))
    np.testing.assert_array_equal(actual, np.array([[float(after2 - after1)]], np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 1), (129, 1), (129, 2), (259, 2)])
def test_kernel_environment_isolation(nenv, group):
    env = np.arange(nenv)[::-1, None]
    index = env + np.arange(5)
    velocity = -(index + 1).astype(np.float32)
    ratio = (index % 9 + 1).astype(np.float32) / 10
    valid = index % 3 != 2
    enabled = index % 5 != 3
    before = _kernel_check(velocity, ratio, valid, enabled, group=group)
    ratio[-1, 0] = .75
    velocity[-1, 1] = 4
    valid[-1, 2] = True
    enabled[-1, 3] = True
    after = _kernel_check(velocity, ratio, valid, enabled, group=group)
    np.testing.assert_array_equal(after[:-1], before[:-1], strict=True)
    assert np.all(after[-1, :4] != before[-1, :4])
    assert after[-1, 4] == before[-1, 4]


@pytest.mark.simulator
def test_inactive_padding_and_broadcast():
    velocity = np.array([[-np.inf, -2, np.nan, -3], [-4, -5, 0, -6]], np.float32)
    ratio = np.array([0, np.nan, 1, .5], np.float32)
    valid = np.array([[False], [True]])
    enabled = np.array([True, False, True, True])
    with np.errstate(invalid="raise"):
        actual = _kernel_check(velocity, ratio, valid, enabled)
    np.testing.assert_array_equal(actual, np.array([[0, 0, 0, 0], [0, 0, 0, 3]], np.float32), strict=True)


@pytest.mark.simulator
def test_physical_tail():
    from neuron_sim.runtime import conv as _conv

    launch = _conv.Kernel.simulate_batch
    outputs = []

    def observe(leaf, *args):
        output = launch(leaf, *args)
        outputs.append(output)
        return output

    with patch.object(_conv.Kernel, "simulate_batch", observe):
        _kernel_check(np.full((129, 2), -4, np.float32), np.float32(.5), True)
    assert len(outputs) == 2
    np.testing.assert_array_equal(outputs[1][0], 2)
    np.testing.assert_array_equal(outputs[1][1:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(7, 0), (0, 3)])
def test_empty(shape):
    from neuron_sim.contact.material.restitution_target import kernel
    from neuron_sim.runtime import conv as _conv

    velocity = np.empty(shape, np.float32)
    with patch.object(_conv.Kernel, "simulate_batch", side_effect=AssertionError):
        actual = kernel.restitution_target(velocity, np.float32(.5), True)
    np.testing.assert_array_equal(actual, numpy_ref(velocity, np.float32(.5), True), strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.contact.material.restitution_target import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    leaf = kernel.build(nslot=5)
    assert isinstance(leaf, _conv.Kernel)
    assert (leaf.segment, leaf.reads, leaf.writes) == (kernel.BINDING.segment, kernel.BINDING.reads,
                                                       kernel.BINDING.writes)
    index = np.arange(128 * 5).reshape(128, 5)
    velocity = (index % 13 - 8).astype(np.float32)
    ratio = (index % 9).astype(np.float32) / 10
    valid, enabled = index % 4 != 0, index % 7 != 0
    velocity[0, :2] = [-np.inf, -1e-20]
    expected = _kernel_check(velocity, ratio, valid, enabled)
    args = [field.astype(dtype).reshape(shape) for field, dtype, shape in
            zip((velocity, ratio, valid, enabled), leaf.dtypes, leaf.shapes, strict=True)]
    compiler = compiled.fresh()
    neff, output = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    np.testing.assert_array_equal(output[:, 0], expected, strict=True)


@DTYPES
@pytest.mark.parametrize(
    "speed, coefficient, valid, enabled, expected",
    [
        pytest.param(-4, 0, True, True, 0, id="inelastic"),
        pytest.param(-4, 1, True, True, 4, id="elastic"),
        pytest.param(-3, 0.25, True, True, 0.75, id="closing"),
        pytest.param(3, 0.25, True, True, 0, id="separating"),
        pytest.param(0, 1, True, True, 0, id="stationary"),
        pytest.param(-2, 1, False, True, 0, id="invalid"),
        pytest.param(-2, 1, True, False, 0, id="disabled"),
        pytest.param(-1e-20, 1, True, True, 1e-20, id="slow-closing"),
    ],
)
def test_reference_single_slot(dtype, speed, coefficient, valid, enabled, expected):
    actual = restitution_target(
        np.array([[speed]], dtype), np.array([[coefficient]], dtype), np.array([[valid]]), enabled
    )
    np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)


@DTYPES
@pytest.mark.parametrize(
    "mass1, mass2, speed1, speed2, coefficient",
    [(2, 5, 3, -1, 0), (7, 1, -2, -5, 1), (3, 8, 4.3, 1.2, 0.37), (1, 4, 0.8, -2.7, 0.63)],
)
def test_reference_two_body_impulse(dtype, mass1, mass2, speed1, speed2, coefficient):
    velocity = np.array([[dtype(speed2) - dtype(speed1)]], dtype)
    restitution = np.array([[coefficient]], dtype)
    relative = Fraction(float(velocity.item()))
    ratio = Fraction(float(restitution.item()))
    impulse = -(1 + ratio) * relative / (Fraction(1, mass1) + Fraction(1, mass2))
    after1 = -impulse / mass1
    after2 = relative + impulse / mass2
    assert mass1 * after1 + mass2 * after2 == mass2 * relative
    expected = np.array([[float(after2 - after1)]], dtype)
    actual = restitution_target(velocity, restitution, np.ones_like(velocity, bool))
    np.testing.assert_array_equal(actual, expected, strict=True)


@DTYPES
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_reference_environment_isolation(dtype, nenv):
    env = np.arange(nenv)[:, None]
    velocity = np.array([-4, -2, -8, -1], dtype) - env.astype(dtype)
    coefficients = ((env + np.arange(4)) % 9).astype(dtype) / 8
    valid = (env + np.arange(4)) % 3 != 2
    enabled = (env + np.arange(4)) % 5 != 3
    expected = np.zeros_like(velocity)
    for row, slot in np.ndindex(velocity.shape):
        if valid[row, slot] and enabled[row, slot]:
            expected[row, slot] = ((4, 2, 8, 1)[slot] + row) * ((row + slot) % 9) / 8
    order = np.arange(nenv)[::-1]
    actual = restitution_target(velocity[order], coefficients[order], valid[order], enabled[order])
    np.testing.assert_array_equal(actual, expected[order], strict=True)


@DTYPES
def test_inactive_padding(dtype):
    velocity = np.array([[-np.inf, -2, np.nan, -3]], dtype)
    coefficients = np.array([[0, np.nan, 1, 0.5]], dtype)
    valid = np.array([[False, True, False, True]])
    enabled = np.array([[True, False, True, True]])
    with np.errstate(invalid="raise"):
        actual = restitution_target(velocity, coefficients, valid, enabled)
    np.testing.assert_array_equal(actual, np.array([[0, 0, 0, 1.5]], dtype), strict=True)


@DTYPES
def test_empty_slots(dtype):
    velocity = np.empty((7, 0), dtype)
    actual = restitution_target(velocity, np.empty_like(velocity), np.empty_like(velocity, bool))
    np.testing.assert_array_equal(actual, velocity, strict=True)
