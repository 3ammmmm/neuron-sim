"""Closed forms and independent reduced-system solves for directional mass, then the same dynamic queries checked through both NKI execution paths.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.rigid.loads.task_effective_mass.reference import task_effective_mass
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(inputs, expected):
    before = tuple(value.copy() for value in inputs)
    with np.errstate(all="raise"):
        result = task_effective_mass(*inputs)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original, strict=True)
    dtype = inputs[0].dtype
    limit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    reachable = np.asarray(expected[-1], dtype=bool)
    np.testing.assert_array_equal(result.reachable, reachable, strict=True)
    assert np.all(result.generalized_response[~inputs[-1]] == 0)
    for name, actual, target in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        reference = np.asarray(target, dtype=np.float64)
        assert actual.dtype == dtype and actual.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        if name != "unit_direction":
            np.testing.assert_array_equal(actual[~reachable], reference[~reachable])
        ratio = np.abs(actual[finite] - reference[finite]) / (limit * (1 + np.abs(reference[finite])))
        peak = ratio.max(initial=0.)
        assert peak <= 1, name
    return result


def _dense(mass, jacobian, direction, mask):
    mass, jacobian, direction = (value.astype(np.float64) for value in (mass, jacobian, direction))
    unit = direction / np.linalg.norm(direction)
    response = np.zeros(mask.size)
    response[mask] = np.linalg.solve(mass[np.ix_(mask, mask)], jacobian[:, mask].T @ unit)
    mobility = unit @ (jacobian @ response)
    return unit, response, mobility, 1 / mobility, True


@pytest.mark.parametrize("batch", [1, 7, 129])
def test_independent_solve_and_permutation(dtype, batch):
    rng = np.random.default_rng(538)
    basis = rng.normal(size=(batch, 5, 5)).astype(dtype)
    mass = basis @ basis.swapaxes(1, 2) + 5 * np.eye(5, dtype=dtype)
    jacobian = rng.normal(size=(batch, 3, 5)).astype(dtype)
    direction = rng.normal(size=(batch, 3)).astype(dtype)
    mask = rng.random((batch, 5)) > .35
    mask[:, 0] = True
    mask[0] = True
    inputs = mass, jacobian, direction, mask
    rows = [_dense(*row) for row in zip(*inputs, strict=True)]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = reference_check(inputs, expected)
    order = rng.permutation(batch)
    permuted = reference_check(tuple(value[order] for value in inputs), tuple(value[order] for value in expected))
    for actual, original in zip(permuted, result, strict=True):
        np.testing.assert_array_equal(actual, original[order], strict=True)


def test_diagonal_direction_scaling(dtype):
    scales = np.array([1, 8, -2, np.finfo(dtype).tiny, np.finfo(dtype).max / 8], dtype=dtype)
    mass = np.broadcast_to(np.diag(np.array([2, 4], dtype)), (5, 2, 2))
    jacobian = np.broadcast_to(np.diag(np.array([2, 1], dtype)), mass.shape)
    direction = scales[:, None] * np.array([3, 4], dtype)
    sign = np.sign(scales[:, None])
    reference_check((mass, jacobian, direction, np.ones((5, 2), bool)),
                    (sign * [.6, .8], sign * [.6, .2], [.88] * 5, [25 / 22] * 5, [True] * 5))


def test_coupled_mass_and_locks(dtype):
    mass = np.tile(np.array([[4, 2], [2, 3]], dtype), (4, 1, 1))
    jacobian = np.tile(np.eye(2, dtype=dtype), (4, 1, 1))
    direction = np.tile(np.array([1, 0], dtype), (4, 1))
    mask = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], bool)
    reference_check((mass, jacobian, direction, mask),
                    (direction, [[3 / 8, -1 / 4], [1 / 4, 0], [0, 0], [0, 0]],
                     [3 / 8, 1 / 4, 0, 0], [8 / 3, 4, np.inf, np.inf], [True, True, False, False]))


def test_rank_deficient_projection_and_zero(dtype):
    mass = np.tile(np.eye(2, dtype=dtype), (3, 1, 1))
    jacobian = np.tile(np.array([[1, 2], [3, 6]], dtype), (3, 1, 1))
    direction = np.array([[3, -1], [1, 0], [0, 0]], dtype)
    unit = [[3 / np.sqrt(10), -1 / np.sqrt(10)], [1, 0], [0, 0]]
    result = reference_check((mass, jacobian, direction, np.ones((3, 2), bool)),
                             (unit, [[0, 0], [1, 2], [0, 0]], [0, 5, 0], [np.inf, .2, np.inf], [False, True, False]))
    np.testing.assert_array_equal(result.unit_direction[2], 0)


def test_invalid_rows_isolated(dtype):
    mass = np.tile(np.eye(2, dtype=dtype), (9, 1, 1))
    jacobian = mass.copy()
    direction = np.tile(np.array([0, 1], dtype), (9, 1))
    mask = np.ones((9, 2), bool)
    mass[0, 0, 1] = 1
    mass[1] = [[1, 2], [2, 1]]
    mass[2] = 2
    mass[3, 0, 0] = -1
    mask[3, 0] = False
    mass[4, 0, 0] = np.inf
    jacobian[5, 1, 0] = np.nan
    direction[6, 0] = -np.inf
    jacobian[7, 1, 1] = np.finfo(dtype).max
    unit = direction.copy()
    unit[6] = 0
    reference_check((mass, jacobian, direction, mask),
                    (unit, [[0, 0]] * 8 + [[0, 1]], [0] * 8 + [1], [np.inf] * 8 + [1], [False] * 8 + [True]))


def test_small_load_and_widely_separated_components(dtype):
    mass = np.ones((1, 1, 1), dtype)
    jacobian = np.array([[[2.**-16], [0]]], dtype)
    direction = np.array([[np.finfo(dtype).max, np.finfo(dtype).tiny]], dtype)
    reference_check((mass, jacobian, direction, np.ones((1, 1), bool)),
                    ([[1, 0]], [[2.**-16]], [2.**-32], [2.**32], [True]))


def test_no_dofs(dtype):
    inputs = np.empty((1, 0, 0), dtype), np.empty((1, 1, 0), dtype), np.ones((1, 1), dtype), np.empty((1, 0), bool)
    reference_check(inputs, ([[1]], [[]], [0], [np.inf], [False]))


def test_reject_incompatible_inputs(dtype):
    mass = np.eye(2, dtype=dtype)[None]
    direction = np.ones((1, 2), dtype)
    mask = np.ones((1, 2), bool)
    for index, wrong in enumerate((mass[:, :1], mass[0], direction.T, mask.astype(int))):
        inputs = [mass, mass, direction, mask]
        inputs[index] = wrong
        with pytest.raises(ValueError):
            task_effective_mass(*inputs)
    with pytest.raises(ValueError):
        task_effective_mass(mass, mass, direction.astype(np.float16), mask)


def _random(batch):
    rng = np.random.default_rng(538)
    basis = rng.normal(size=(batch, 5, 5)).astype(np.float32)
    mass = basis @ basis.swapaxes(1, 2) + 5 * np.eye(5, dtype=np.float32)
    jacobian = rng.normal(size=(batch, 3, 5)).astype(np.float32)
    direction = rng.normal(size=(batch, 3)).astype(np.float32)
    mask = rng.random((batch, 5)) > .35
    mask[:, 0] = True
    mask[0] = True
    return mass, jacobian, direction, mask


def _case(name):
    if name == "tail":
        return _random(129)
    if name == "no_dofs":
        return np.empty((1, 0, 0), "f"), np.empty((1, 1, 0), "f"), np.ones((1, 1), "f"), np.empty((1, 0), bool)
    if name == "small_load":
        return (np.ones((1, 1, 1), "f"), np.array([[[2.**-16], [0]]], "f"),
                np.array([[np.finfo("f").max, np.finfo("f").tiny]], "f"), np.ones((1, 1), bool))
    batch = {"coupled": 1, "bad": 10, "dynamic": 129}.get(name, 7)
    mass = np.tile(np.array([[4, 2], [2, 3]], "f"), (batch, 1, 1))
    jacobian = np.tile(np.eye(2, dtype="f"), (batch, 1, 1))
    direction = np.tile(np.array([1, 0], "f"), (batch, 1))
    mask = np.ones((batch, 2), bool)
    if name == "locks":
        mask[:3] = [[False, False], [True, False], [False, True]]
        direction[3:] = [3, -4]
        mask[3:, 0] = False
    elif name == "zero":
        direction[::2] = 0
    elif name == "dynamic":
        direction[1::2] = [-1, 2]
        direction[-1] = [0, 1]
    elif name == "projection":
        jacobian[:] = [[1, 2], [3, 6]]
        direction[::2] = [3, -1]
        jacobian[-1] = 0
    elif name == "scales":
        direction[:] = [3, 4]
        direction *= np.array([1, 8, -2, np.finfo("f").tiny, np.finfo("f").max / 8, 1e-20, -1e20], "f")[:, None]
    elif name == "bad":
        mass[0, 0, 1] = 1
        mass[1] = [[1, 2], [2, 1]]
        mass[2] = 2
        mass[3, 0, 0] = -1
        mask[3, 0] = False
        mass[4, 1, 1] = np.inf
        jacobian[5, 1, 0] = np.nan
        direction[6, 1] = -np.inf
        jacobian[7, 0, 0] = np.finfo("f").max
        direction[8, 0] = np.nan
    elif name == "cutoff":
        mass[::2] = [[1, 1], [1, 1 + np.finfo("f").eps]]
        mask[0, 1] = False
    elif name == "empty_task":
        jacobian, direction = jacobian[:, :0], direction[:, :0]
    else:
        assert name == "coupled"
    return mass, jacobian, direction, mask


def _compiled(program, data, directory):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in program.output_names}
    for index, args in enumerate(program.batches(data)):
        folder = directory / str(index)
        folder.mkdir()
        neff, values = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        for name, value in zip(program.output_names, values, strict=True):
            assert value.dtype == (np.int32 if name == "reachable" else np.float32)
            chunks[name].append(value)
    fields = {}
    for name, parts in chunks.items():
        host = getattr(data, name)
        fields[name] = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
    return data.replace(**fields)


def kernel_check(result, reference, mask):
    np.testing.assert_array_equal(result.reachable, reference.reachable)
    np.testing.assert_array_equal(result.generalized_response[~mask], 0.)
    for name in reference._fields[:-1]:
        got, want = getattr(result, name), getattr(reference, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        finite = np.isfinite(want)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        if name != "unit_direction":
            np.testing.assert_array_equal(got[~reference.reachable], want[~reference.reachable])
        else:
            zero = ~want.any(axis=1)
            np.testing.assert_array_equal(got[zero], 0.)
        ratio = np.zeros(want.shape, np.float64)
        expected = want[finite].astype(np.float64)
        ratio[finite] = abs(got[finite] - expected) / ((abs(expected) + 1) * 16 * np.finfo("f").eps)
        if ratio.size:
            location = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (name, location, got[location], want[location])


@pytest.mark.simulator
@pytest.mark.parametrize("level", ["nki", pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", ["coupled", "locks", "zero", "dynamic", "projection", "scales", "bad", "cutoff",
                                  "tail", "small_load", "no_dofs", "empty_task"])
def test_query(level, case, tmp_path):
    from neuron_sim.rigid.loads.task_effective_mass import kernel
    from tests.support import kernel_contract_checks as _testing

    inputs = _case(case)
    original = tuple(value.copy() for value in inputs)
    reference = task_effective_mass(*inputs)
    if case == "coupled":
        np.testing.assert_allclose(reference.generalized_response, [[3 / 8, -1 / 4]], rtol=16 * np.finfo("f").eps)
    if level == "nki":
        with _testing.simulator_only():
            result = kernel.task_effective_mass(*inputs)
    else:
        data = kernel.bind(*inputs)
        program = kernel.build(nv=data.mass.shape[1], task=data.direction.shape[1])
        result = _compiled(program, data, tmp_path)
    kernel_check(result, reference, inputs[-1])
    for value, saved in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(value, saved)
