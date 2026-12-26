"""Scalar checks for generalized force snapshots.

Two-level checks for runtime force queries, including masked cancellation.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.view_force_budget.reference import SOURCES, view_force_budget
from neuron_sim.types import make_data_class
from tests.support import compiled as compiled_support

FIELDS = ("qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator", "qfrc_constraint")
Frame = make_data_class(FIELDS)
ALL = np.ones(5, bool)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def error_ratio(actual, parts, dtype):
    expected = math.fsum(parts)
    if dtype == np.float64:
        assert actual == expected
        return 0.0
    bound = 16 * float(np.finfo(np.float32).eps) * (math.fsum(map(abs, parts)) + 1)
    ratio = abs(float(actual) - expected) / bound
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_scalar_dynamic(dtype, nenv):
    assert SOURCES == FIELDS
    rng = np.random.default_rng(281)
    arrays = rng.integers(-(2**45), 2**45, size=(6, nenv, 11)).astype(dtype) / dtype(2**44)
    arrays.flags.writeable = False
    data = Frame(nenv, dtype, *arrays[:5])
    ids = rng.integers(0, 11, size=(nenv, 6))
    ids[:, -1] = ids[:, 0]
    masks = rng.random((nenv, 6, 5)) > 0.5
    peak = 0.0
    for order, mask in ((ids, masks), (ids[:, ::-1], ~masks)):
        result = view_force_budget(data, order, mask, arrays[5])
        np.testing.assert_array_equal(result.available, ALL, strict=True)
        for output in (result.terms, result.selected, result.unselected, result.residual):
            assert output.dtype == dtype
            assert not np.shares_memory(output, arrays)
        for env, slot in np.ndindex(order.shape):
            dof = order[env, slot]
            parts = [float(array[env, dof]) for array in arrays[:5]]
            parts[1] = -parts[1]
            np.testing.assert_array_equal(result.terms[env, slot], parts)
            chosen = mask[env, slot]
            selected = [value for index, value in enumerate(parts) if chosen[index]]
            other = [value for index, value in enumerate(parts) if not chosen[index]]
            balance = [*parts, -float(arrays[5, env, dof])]
            peak = max(
                peak,
                error_ratio(result.selected[env, slot], selected, dtype),
                error_ratio(result.unselected[env, slot], other, dtype),
                error_ratio(result.residual[env, slot], balance, dtype),
            )


def frame(dtype):
    return Frame(1, dtype, *(np.array([[value]], dtype) for value in (2, 7, -3, 5, 11)))


@pytest.mark.parametrize("bits", range(32))
def test_source_combinations(dtype, bits):
    mask = [(bits & (1 << index)) != 0 for index in range(5)]
    result = view_force_budget(frame(dtype), [0], mask, np.array([[8]], dtype))
    signed = [2, -7, -3, 5, 11]
    subtotal = sum(value for value, take in zip(signed, mask, strict=True) if take)
    np.testing.assert_array_equal(result.terms, [[signed]])
    np.testing.assert_array_equal(result.selected, [[subtotal]])
    np.testing.assert_array_equal(result.unselected, [[8 - subtotal]])
    np.testing.assert_array_equal(result.residual, [[0]])


def test_cancellation(dtype):
    large = 2 ** (np.finfo(dtype).nmant + 2)
    data = Frame(1, dtype, *(np.array([[value]], dtype) for value in (large, large, 1, -3, 2)))
    result = view_force_budget(data, [0, 0], [True, True, False, False, True], np.array([[3]], dtype))
    np.testing.assert_array_equal(result.selected, [[2, 2]])
    np.testing.assert_array_equal(result.unselected, [[-2, -2]])
    np.testing.assert_array_equal(result.residual, [[-3, -3]])


def test_missing_and_invalid(dtype):
    force = np.array([[2, 5], [np.nan, np.inf], [-1, 4]], dtype)
    data = make_data_class(["qfrc_bias"])(3, dtype, force)
    ids = [[1, 0], [-1, 99], [0, 0]]
    mask = np.stack([ALL, ALL, ~ALL])
    with np.errstate(all="raise"):
        result = view_force_budget(data, ids, mask, force, valid=[True, False, True])
    np.testing.assert_array_equal(result.available, [False, True, False, False, False])
    np.testing.assert_array_equal(result.terms[1], np.zeros((2, 5)))
    np.testing.assert_array_equal(result.selected, [[-5, -2], [0, 0], [0, 0]])
    np.testing.assert_array_equal(result.unselected, [[0, 0], [0, 0], [1, 1]])
    np.testing.assert_array_equal(result.residual, [[-10, -4], [0, 0], [2, 2]])


def test_no_sources(dtype):
    data = make_data_class([])(2, dtype)
    result = view_force_budget(data, [1, 0], ALL, np.array([[1, 3], [2, 4]], dtype))
    assert not any(output.any() for output in result[:-1])
    np.testing.assert_array_equal(result.residual, [[-3, -1], [-4, -2]])


@pytest.mark.parametrize("nenv, ids", [(0, [0]), (3, []), (2, [-1])])
def test_empty_or_inactive(dtype, nenv, ids):
    inertia = np.empty((nenv, 0), dtype)
    data = Frame(nenv, dtype, *([inertia] * 5))
    result = view_force_budget(data, ids, ALL, inertia, valid=np.zeros(nenv, bool))
    assert result.terms.shape == (nenv, len(ids), 5)
    assert not result.terms.any()
    for output in result[2:]:
        np.testing.assert_array_equal(output, np.zeros((nenv, len(ids)), dtype), strict=True)


@pytest.mark.parametrize("ids", [[-1], [1], np.array([2**64 - 1], np.uint64)])
def test_bad_dof(dtype, ids):
    with pytest.raises(IndexError):
        view_force_budget(frame(dtype), ids, ALL, np.zeros((1, 1), dtype))


@pytest.mark.parametrize("ids, mask, valid", [
    ([0.0], ALL, None), ([[0], [0]], ALL, None), ([0], [1] * 5, None),
    ([0], ALL[:-1], None), ([0], ALL, [1]), ([0], ALL, [True, False]),
])
def test_bad_selection(dtype, ids, mask, valid):
    with pytest.raises(ValueError):
        view_force_budget(frame(dtype), ids, mask, np.zeros((1, 1), dtype), valid=valid)


def test_bad_fields(dtype):
    data = frame(dtype)
    with pytest.raises(ValueError, match="qfrc_passive"):
        view_force_budget(data, [0], ALL, np.zeros((1, 2), dtype))
    with pytest.raises(ValueError, match="inertia"):
        view_force_budget(data, [0], ALL, np.zeros((1, 1), int))


def _case(case, nenv):
    rng = np.random.default_rng(128 + nenv)
    arrays = rng.standard_normal((6, nenv, 11), dtype=np.float32)
    ids = rng.integers(0, 11, (nenv, 6), dtype=np.int32)
    ids[:, -1] = ids[:, 0]
    mask = rng.random((nenv, 6, 5)) < 0.5
    mask[:, -1] = ~mask[:, 0]
    valid = np.ones(nenv, bool)
    fields = dict(zip(SOURCES, arrays[:5], strict=True))
    if case == "combinations":
        ids = np.zeros(32, np.int64)
        mask = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(bool)[None]
        arrays[:, 0, 0] = [2, 7, -3, 5, 11, 8]
    elif case == "cancel":
        arrays[:, :, 0] = np.array([2**25, 2**25, 1, -3, 2, 3])[:, None]
        ids = [0, 0]
        mask = np.array([True, True, False, False, True])
    elif case == "invalid":
        valid[::3] = False
        ids[~valid] = [-1, 11, 2**30, -9, 99, -2**31]
        arrays[:, ~valid] = np.nan
        arrays[5, ~valid] = np.inf
    elif case == "missing":
        fields = {SOURCES[1]: arrays[1], SOURCES[3]: arrays[3]}
        mask = mask[:, 0]
    elif case == "absent":
        fields = {}
        mask = np.ones(5, bool)
    elif case == "tail":
        arrays[:, -1] = arrays[:, 0]
        ids[-1] = ids[0, ::-1]
        mask[-1] = ~mask[0, ::-1]
    elif case == "single":
        ids = [10]
        mask = np.zeros(5, bool)
    data = make_data_class(tuple(fields))(nenv, np.float32, *fields.values())
    return data, np.asarray(ids), mask, arrays[5], valid


def _check(actual, expected, ids, mask, inertia, valid):
    np.testing.assert_array_equal(actual.available, expected.available, strict=True)
    np.testing.assert_array_equal(actual.terms, expected.terms, strict=True)
    parts = np.abs(expected.terms.astype(np.float64))
    if mask.ndim == 2:
        mask = mask[:, None, :]
    mass = np.zeros(expected.residual.shape, np.float64)
    indices = np.broadcast_to(ids, mass.shape)
    mass[valid] = np.abs(np.take_along_axis(inertia[valid], indices[valid], axis=1))
    scales = (parts.sum(-1, where=mask), parts.sum(-1, where=~mask), parts.sum(-1) + mass)
    for name, scale in zip(("selected", "unselected", "residual"), scales, strict=True):
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        np.testing.assert_array_equal(got[~valid], 0)
        error = np.abs(got.astype(np.float64) - ref)
        ratio = (error / (16 * float(np.finfo(np.float32).eps) * (scale + 1))).max()
        assert ratio <= 1


@pytest.mark.parametrize("compiled", [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=["nki", "trn2"])
@pytest.mark.parametrize("case,nenv", [
    ("single", 1), ("random", 7), ("combinations", 1), ("cancel", 7), ("invalid", 7),
    ("missing", 7), ("absent", 1), ("tail", 129), ("invalid", 129),
])
def test_budget(case, nenv, compiled, tmp_path):
    from neuron_sim.sensors.observation.view_force_budget import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data, ids, mask, inertia, valid = _case(case, nenv)
    expected = view_force_budget(data, ids, mask, inertia, valid=valid)
    if compiled:
        compiler = compiled_support.fresh()
        batches = []

        def launch(kernel, *args):
            folder = tmp_path / str(len(batches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batches.append(kernel)
            return outputs

        actual = device._run(data, ids, mask, inertia, valid, launch)
        assert len(batches) == (nenv + 127) // 128
        assert all(kernel is batches[0] for kernel in batches)
    else:
        with _testing.simulator_only():
            actual = device.view_force_budget(data, ids, mask, inertia, valid=valid)
    _check(actual, expected, ids, mask, inertia, valid)
    if case == "cancel":
        np.testing.assert_array_equal(actual.selected, 2)
        np.testing.assert_array_equal(actual.unselected, -2)
        np.testing.assert_array_equal(actual.residual, -3)
    if case == "combinations":
        np.testing.assert_array_equal(actual.terms[0, 0], [2, -7, -3, 5, 11])
        np.testing.assert_array_equal(actual.residual, 0)


@pytest.mark.simulator
def test_input_contract():
    from neuron_sim.sensors.observation.view_force_budget import kernel as device

    data, _, mask, inertia, _ = _case("single", 1)
    for ids in ([-1], [11], np.array([2**64 - 1], np.uint64)):
        with pytest.raises(IndexError):
            device.view_force_budget(data, ids, mask, inertia)
    with pytest.raises(ValueError):
        device.view_force_budget(data, [0], mask.astype(np.int32), inertia)
    result = device.view_force_budget(data, [], mask, inertia)
    assert result.terms.shape == (1, 0, 5)
    assert result.residual.shape == (1, 0)
