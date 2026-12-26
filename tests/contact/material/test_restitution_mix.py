"""Two-material restitution mixing: the kernel in the NKI simulator and as a trn2 compiled program, and the reference
against exact rational arithmetic.
"""

from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.contact.material.restitution_mix.reference import restitution_mix
from neuron_sim.contact.material.restitution_mix.reference import restitution_mix as reference
from neuron_sim.contact.material.restitution_target.reference import restitution_target

RULES = ("min", "max", "mean", "product")
kernel_rules = pytest.mark.parametrize("rule", RULES)
environments = pytest.mark.parametrize("nenv", (1, 7, 129))
DTYPES = pytest.mark.parametrize("dtype", [np.float64, np.float32])
reference_rules = pytest.mark.parametrize("rule", ["min", "max", "mean", "product"])


def _materials(nenv):
    env = np.arange(nenv)[:, None]
    slot = np.arange(8)
    left = ((env + 3 * slot) % 13).astype(np.float32) / 13
    right = ((5 * env + slot + 1) % 11).astype(np.float32) / 11
    left[:, :5] = [0.25, 0.75, 0.5, 0, 1]
    right[:, :5] = [0.75, 0.25, 0.5, 1, 0.75]
    valid = (env + slot) % 4 != 0
    valid[:, :5] = True
    return left, right, valid


@pytest.mark.simulator
@environments
@pytest.mark.parametrize("rule, exact", [
    ("min", [0.25, 0.25, 0.5, 0, 0.75]),
    ("max", [0.75, 0.75, 0.5, 1, 1]),
    ("mean", [0.5, 0.5, 0.5, 0.5, 0.875]),
    ("product", [0.1875, 0.1875, 0.25, 0, 0.75]),
])
def test_rule_swap_and_rebind(nenv, rule, exact):
    from neuron_sim.contact.material.restitution_mix import kernel as mix
    from tests.support import kernel_contract_checks as _testing

    first, second, valid = _materials(nenv)
    kernel = mix.build(mix.MixSpec(valid.shape[1], rule))
    for left, right in ((first, second), (second, first)):
        expected = reference(left, right, valid, rule)
        changed = left.copy()
        changed[-1, :2] = [1, 0]
        with _testing.simulator_only(), patch.object(kernel, "simulate_batch", wraps=kernel.simulate_batch) as launch:
            original = kernel.simulate(mix.bind(left, right, valid)).restitution
            updated = kernel.simulate(mix.bind(changed, right, valid)).restitution
        assert launch.call_count == 2 * ((nenv + 127) // 128)
        np.testing.assert_array_equal(original, expected, strict=True)
        np.testing.assert_array_equal(original[0, :5], np.array(exact, np.float32), strict=True)
        np.testing.assert_array_equal(updated, reference(changed, right, valid, rule), strict=True)
        np.testing.assert_array_equal(updated[:-1], original[:-1], strict=True)
        assert np.any(updated[-1] != original[-1])


@pytest.mark.simulator
@kernel_rules
@environments
def test_broadcast_and_mask(rule, nenv):
    from neuron_sim.contact.material.restitution_mix import kernel as mix
    from tests.support import kernel_contract_checks as _testing

    shared = np.array([0.75, 0.25, 1, 0.625], np.float32)
    per_env = ((np.arange(nenv)[:, None] % 7 + 1) / 8).astype(np.float32)
    valid = (np.arange(nenv)[:, None] + np.arange(4)) % 3 != 0
    for left, right in ((shared, per_env), (per_env, shared)):
        for mask in (valid, ~valid):
            with _testing.simulator_only():
                actual = mix.restitution_mix(left, right, mask, rule)
            np.testing.assert_array_equal(actual, reference(left, right, mask, rule), strict=True)
            np.testing.assert_array_equal(actual != 0, mask, strict=True)


@pytest.mark.simulator
@kernel_rules
def test_invalid_and_empty(rule):
    from neuron_sim.contact.material.restitution_mix import kernel as mix
    from tests.support import kernel_contract_checks as _testing

    left = np.array([[np.inf, 0, np.nan, 1, 1]], np.float32)
    right = np.array([[-np.inf, np.inf, 1, 1, 1]], np.float32)
    valid = np.array([[False, False, False, False, True]])
    with np.errstate(invalid="raise"), _testing.simulator_only():
        actual = mix.restitution_mix(left, right, valid, rule)
    np.testing.assert_array_equal(actual, reference(left, right, valid, rule), strict=True)
    empty = np.empty((7, 0), np.float32)
    np.testing.assert_array_equal(mix.restitution_mix(empty, empty, np.empty_like(empty, bool), rule),
                                  empty, strict=True)


@pytest.mark.simulator
def test_kernel_explicit_rule_required():
    from neuron_sim.contact.material.restitution_mix import kernel as mix

    inputs = _materials(1)
    with pytest.raises(TypeError):
        mix.restitution_mix(*inputs)
    with pytest.raises(ValueError, match="default"):
        mix.restitution_mix(*inputs, "default")


@pytest.mark.compiled
@kernel_rules
def test_compiled_batch(rule, tmp_path):
    from neuron_sim.contact.material.restitution_mix import kernel as mix
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs = _materials(7)
    kernel = mix.build(mix.MixSpec(8, rule))
    args = next(kernel.batches(mix.bind(*inputs)))
    np.testing.assert_array_equal(args[2][:7, 0, 0], inputs[2].astype(np.int32), strict=True)
    neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    np.testing.assert_array_equal(output[:7, 0, 0], reference(*inputs, rule), strict=True)


def _frames(nenv):
    env = np.arange(nenv)[:, None]
    slot = np.arange(8)
    left = ((env + 3 * slot + 1) / 1024).astype(np.float32)
    right = ((2 * env + 5 * slot + 160) / 1024).astype(np.float32)
    left[:, 1::2], right[:, 1::2] = right[:, 1::2].copy(), left[:, 1::2].copy()
    left[:, 2:4] = [0, 1]
    right[:, 2:4] = [1, 0.5]
    valid = (slot < 4) | ((env + slot) % 3 != 0)
    yield left, right, valid

    left, right = 1 - left, 1 - right
    valid = (slot < 4) | ~valid
    yield left, right, valid

    left, right = left.copy(), right.copy()
    left[-1, :2] = [0.25, 0.375]
    right[-1, :2] = [0.5, 0.125]
    yield left, right, valid


def _compiled(kernel, inputs, folder):
    from neuron_sim.contact.material.restitution_mix import kernel as mix
    from tests.support import compiled

    left, right, valid = inputs
    expected_args = left, right, valid.astype(np.int32)
    chunks = []
    for batch, args in enumerate(kernel.batches(mix.bind(*inputs))):
        rows = slice(128 * batch, 128 * (batch + 1))
        count = len(valid[rows])
        assert count > 0
        for arg, field in zip(args, expected_args, strict=True):
            np.testing.assert_array_equal(arg[:count, 0, 0], field[rows], strict=True)
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, output = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert output.shape == (128, 1, 1, valid.shape[1])
        chunks.append(output[:count, 0, 0])
    return np.concatenate(chunks)


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("rule", RULES)
def test_compiled_rebind(rule, nenv, tmp_path, monkeypatch):
    from neuron_sim.contact.material.restitution_mix import kernel as mix

    kernel = mix.build(mix.MixSpec(8, rule))
    results = []
    for frame, inputs in enumerate(_frames(nenv)):
        expected = reference(*inputs, rule)
        actual = _compiled(kernel, inputs, tmp_path / str(frame))
        np.testing.assert_array_equal(actual, expected, strict=True)
        for other in RULES:
            if other != rule:
                assert not np.array_equal(actual, reference(*inputs, other))
        if nenv > 1:
            assert not np.array_equal(actual[-1], actual[0])
        results.append(actual)

    first, second, updated = results
    assert np.all(first[:, 0] != second[:, 0])
    np.testing.assert_array_equal(updated[:-1], second[:-1], strict=True)
    assert updated[-1, 0] != second[-1, 0]


@DTYPES
@pytest.mark.parametrize(
    "rule, expected",
    [
        ("min", [0.25, 0.5, 0, 0.75]),
        ("max", [0.75, 0.5, 0.25, 1]),
        ("mean", [0.5, 0.5, 0.125, 0.875]),
        ("product", [0.1875, 0.25, 0, 0.75]),
    ],
)
def test_material_swap(dtype, rule, expected):
    first = np.array([0.25, 0.5, 0, 1], dtype)
    second = np.array([0.75, 0.5, 0.25, 0.75], dtype)
    valid = np.ones((2, 4), bool)
    for left, right in [(first, second), (second, first)]:
        actual = restitution_mix(left, right, valid, rule)
        np.testing.assert_array_equal(actual, np.array([expected, expected], dtype), strict=True)


def _reference(first, second, rule):
    left = Fraction(float(first))
    right = Fraction(float(second))
    return {
        "min": min(left, right),
        "max": max(left, right),
        "mean": (left + right) / 2,
        "product": left * right,
    }[rule]


@DTYPES
@reference_rules
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_environment_isolation(dtype, rule, nenv):
    env = np.arange(nenv)[:, None]
    slot = np.arange(4)
    first = ((env + 3 * slot) % 13).astype(dtype) / 13
    second = ((5 * env + slot + 1) % 11).astype(dtype) / 11
    valid = (env + slot) % 5 != 3
    velocity = np.array([-4, -2, 1, 0], dtype) - env.astype(dtype)
    expected = np.zeros_like(velocity)
    target = np.zeros_like(velocity)
    for index in np.ndindex(valid.shape):
        if valid[index]:
            expected[index] = float(_reference(first[index], second[index], rule))
            if velocity[index] < 0:
                speed = -Fraction(float(velocity[index]))
                target[index] = float(speed * Fraction(float(expected[index])))

    order = np.arange(nenv)[::-1]
    mixed = restitution_mix(first[order], second[order], valid[order], rule)
    np.testing.assert_array_equal(mixed, expected[order], strict=True)
    actual = restitution_target(velocity[order], mixed, valid[order])
    np.testing.assert_array_equal(actual, target[order], strict=True)


@DTYPES
@reference_rules
def test_shared_and_per_environment(dtype, rule):
    shared = np.array([0.75, 0.25, 1], dtype)
    per_env = np.array([[0.5], [0.125], [0.875]], dtype)
    valid = np.ones((3, 3), bool)
    expected = np.array(
        [[float(_reference(value, coeff, rule)) for coeff in shared] for value in per_env[:, 0]], dtype
    )
    for left, right in [(shared, per_env), (per_env, shared)]:
        np.testing.assert_array_equal(restitution_mix(left, right, valid, rule), expected, strict=True)


@DTYPES
@reference_rules
def test_invalid_padding(dtype, rule):
    first = np.array([[np.inf, 0, np.nan, 1, 1]], dtype)
    second = np.array([[-np.inf, np.inf, 1, 1, 1]], dtype)
    valid = np.array([[False, False, False, False, True]])
    with np.errstate(invalid="raise"):
        actual = restitution_mix(first, second, valid, rule)
    np.testing.assert_array_equal(actual, np.array([[0, 0, 0, 0, 1]], dtype), strict=True)


@DTYPES
@reference_rules
def test_empty_slots(dtype, rule):
    empty = np.empty((7, 0), dtype)
    actual = restitution_mix(empty, empty, np.empty_like(empty, bool), rule)
    np.testing.assert_array_equal(actual, empty, strict=True)


@DTYPES
def test_reference_explicit_rule_required(dtype):
    material = np.ones((1, 1), dtype)
    valid = np.zeros_like(material, bool)
    with pytest.raises(ValueError, match="default"):
        restitution_mix(material, material, valid, "default")
    with pytest.raises(TypeError):
        restitution_mix(material, material, valid)
