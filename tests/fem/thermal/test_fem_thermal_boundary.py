"""Analytic surface integration and independent nodal heat balances.

Compare all thermal outputs on both physical execution paths.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.thermal.fem_heat_transfer.reference import fem_heat_transfer
from neuron_sim.fem.thermal.fem_thermal_boundary.reference import fem_thermal_boundary
from neuron_sim.fem.thermal.fem_thermal_boundary.reference import fem_thermal_boundary as numpy_ref
from tests.support import compiled

REFERENCE_TETS = np.array([[0, 1, 2, 3]])
BASE = np.array([[2, 0, 1]])
REFERENCE_POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]])
EMPTY = np.empty((0, 3), dtype=int)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert np.all(ratio <= 1), ratio.max()


def test_single_face_overlap(dtype):
    position = REFERENCE_POINTS[None].astype(dtype)
    initial = np.array([[10, 12, 14, 16]], dtype=dtype)
    result = fem_thermal_boundary(
        REFERENCE_TETS, BASE, position, 8, [4, -4, 0, 0], [2, 1, 4, 1], initial,
        [True, False, True, False], [13, 99, 14, 99], 0.25,
    )
    assert_array_equal(result.face_power, [[24]])
    assert_array_equal(result.surface_power, [[8, 8, 8, 0]])
    assert_array_equal(result.nodal_power, [[12, 4, 8, 0]])
    assert_array_equal(result.temperature, [[13, 13, 14, 16]])
    assert_array_equal(result.reaction_heat, [[3, 0, -2, 0]])
    assert_array_equal(result.boundary_heat, [7])
    assert_array_equal(initial, [[10, 12, 14, 16]])


def test_zero_capacity(dtype):
    with np.errstate(all='raise'):
        result = fem_thermal_boundary(
            REFERENCE_TETS, BASE, REFERENCE_POINTS[None].astype(dtype), -6, [2, -2, 0, 0], [0, 0, 2, 0],
            np.full((1, 4), 10, dtype=dtype), [False, True, False, False], 5, 0.5,
        )
    assert_array_equal(result.temperature, [[10, 5, 8.5, 10]])
    assert_array_equal(result.unabsorbed_heat, [[-2, 0, 0, 0]])
    assert_array_equal(result.reaction_heat, [[0, 4, 0, 0]])
    assert_array_equal(result.boundary_heat, [-5])


def test_switch_and_withdraw(dtype):
    position = REFERENCE_POINTS[None].astype(dtype)
    initial = np.zeros((1, 4), dtype=dtype)
    first = fem_thermal_boundary(REFERENCE_TETS, BASE, position, 6, 0, 1, initial, True, 4, 0.5)
    assert_array_equal(first.reaction_heat, [[1, 1, 1, 4]])
    second = fem_thermal_boundary(
        REFERENCE_TETS, BASE, position, 0, [8, 0, -8, 0], 1, first.temperature, [False, False, True, False], 3, 0.25,
    )
    assert_array_equal(second.face_power, [[0]])
    assert_array_equal(second.temperature, [[6, 4, 3, 4]])
    assert_array_equal(second.reaction_heat, [[0, 0, 1, 0]])
    last = fem_thermal_boundary(REFERENCE_TETS, EMPTY, position, 0, 0, 1, second.temperature, False, 0, 1)
    assert last.face_power.shape == (1, 0)
    assert_array_equal(last.temperature, [[6, 4, 3, 4]])
    assert_array_equal(last.surface_power, 0)
    assert_array_equal(last.reaction_heat, 0)
    assert_array_equal(last.boundary_heat, 0)


def test_shared_interior_and_collapsed_face(dtype):
    position = np.stack([np.vstack([REFERENCE_POINTS, [0, 0, -2]])] * 2).astype(dtype)
    position[1, 3] = position[1, 0]
    result = fem_thermal_boundary(
        np.array([[0, 1, 2, 3], [2, 1, 0, 4]]), np.array([[0, 2, 1], [3, 1, 0], [1, 0, 4]]),
        position, [100, 6, -3], 0, 1, np.zeros((2, 5), dtype=dtype), False, 0, 1,
    )
    assert_array_equal(result.face_power, [[0, 6, -6], [0, 0, -6]])
    assert_array_equal(result.temperature, [[0, 0, 0, 2, -2], [-2, -2, 0, 0, -2]])


def test_empty_mesh_zero_step(dtype):
    result = fem_thermal_boundary(
        np.empty((0, 4), dtype=int), EMPTY, np.zeros((1, 2, 3), dtype=dtype), 0, 7, 2,
        np.array([[1, 2]], dtype=dtype), [True, False], 5, 0,
    )
    assert_array_equal(result.temperature, [[5, 2]])
    assert_array_equal(result.reaction_heat, [[8, 0]])
    assert_array_equal(result.boundary_heat, [8])


def test_conduction_input(dtype):
    reference = REFERENCE_POINTS.astype(dtype)
    initial = np.array([[0, 2, 0, 0]], dtype=dtype)
    volume = fem_heat_transfer(reference, REFERENCE_TETS, 4, 8, initial, 0)
    result = fem_thermal_boundary(
        REFERENCE_TETS, EMPTY, reference[None], 0, volume.nodal_power, volume.nodal_capacity, initial,
        [True, False, False, False], 0, 0.5,
    )
    assert_array_equal(result.temperature, [[0, 1.5, 0, 0]])
    assert_array_equal(result.reaction_heat, [[-1, 0, 0, 0]])
    assert_array_equal(result.boundary_heat, [-1])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_area_balance(dtype, nenv):
    rng = np.random.default_rng(33033)
    faces = np.array([[2, 0, 1], [3, 1, 2], [0, 3, 2], [1, 0, 3]])
    position = (REFERENCE_POINTS + rng.uniform(-0.25, 0.25, (nenv, 4, 3))).astype(dtype)
    shape = (nenv, 4)
    flux = rng.uniform(-3, 3, shape).astype(dtype)
    conduction = rng.uniform(-2, 2, shape).astype(dtype)
    capacity = rng.uniform(1, 4, shape).astype(dtype)
    initial = rng.uniform(1, 3, shape).astype(dtype)
    target = rng.uniform(1, 3, shape).astype(dtype)
    fixed = rng.random(shape) < 0.5
    step = rng.uniform(0.125, 0.5, nenv).astype(dtype)
    result = fem_thermal_boundary(REFERENCE_TETS, faces, position, flux, conduction, capacity, initial, fixed,
                                  target, step)

    points = position.astype(np.float64)
    weights = np.zeros((4, 4))
    power = np.empty(shape)
    for index, nodes in enumerate(faces):
        edges = points[:, nodes[1:]] - points[:, nodes[:1]]
        area = np.sqrt(np.linalg.det(edges @ edges.transpose(0, 2, 1))) / 2
        power[:, index] = area * flux[:, index]
        weights[index, nodes] = 1 / 3
    surface = power @ weights
    magnitude = np.abs(power) @ weights
    total = conduction + surface
    duration = step.astype(np.float64)[:, None]
    start = initial.astype(np.float64)
    expected = start + duration * total / capacity
    expected[fixed] = target[fixed]
    stored = capacity * (expected - start)
    reaction = np.where(fixed, stored - duration * total, 0)
    boundary = duration[:, 0] * power.sum(axis=1) + reaction.sum(axis=1)
    _reference_check(result.face_power, power, dtype)
    _reference_check(result.surface_power, surface, dtype, magnitude)
    _reference_check(result.nodal_power, total, dtype, magnitude + np.abs(conduction.astype(np.float64)))
    _reference_check(result.temperature, expected, dtype)
    assert_array_equal(result.temperature[fixed], target[fixed])
    assert_array_equal(result.reaction_heat[~fixed], 0)
    assert_array_equal(result.unabsorbed_heat, 0)
    _reference_check(result.reaction_heat, reaction, dtype, np.abs(stored) + np.abs(duration * total))
    _reference_check(result.boundary_heat, boundary, dtype,
                     duration[:, 0] * np.abs(power).sum(1) + np.abs(reaction).sum(1))
    energy = capacity * (result.temperature.astype(np.float64) - start)
    balance = energy.sum(1) - duration[:, 0] * conduction.astype(np.float64).sum(1)
    scale = (capacity * (np.abs(expected) + np.abs(start)) + np.abs(duration * conduction)).sum(1)
    _reference_check(result.boundary_heat, balance, dtype, scale)


KERNEL_TETS = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
FACES = np.array([[3, 1, 0], [0, 2, 1], [1, 0, 4], [0, 3, 2], [2, 4, 1]])
KERNEL_POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [4, 2, 1]], np.float32)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    batches = count()

    def run(program, args):
        if request.param == 'nki':
            with simulator_only():
                return program.run(*args)
        compile_trn2 = compiled.namespace()['compile_trn2']

        def launch(*inputs):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        return program.run(*args, launch=launch)

    return run


def _kernel_check(actual, faces, args):
    expected = numpy_ref(KERNEL_TETS, faces, *args)
    _, _, conduction, capacity, initial, fixed, target, step = args
    fixed = np.broadcast_to(fixed, initial.shape)
    duration = np.broadcast_to(np.asarray(step, np.float32), (len(initial),)).astype(float)
    weights = np.zeros((len(faces), initial.shape[1]))
    weights[np.arange(len(faces))[:, None], faces] = 1 / 3
    magnitude = np.abs(expected.face_power.astype(float))
    surface = magnitude @ weights
    stored = capacity * (expected.temperature.astype(float) - initial)
    heat = duration[:, None] * expected.nodal_power
    scales = dict(surface_power=surface, nodal_power=surface + np.abs(conduction),
                  reaction_heat=np.abs(stored) + np.abs(heat),
                  boundary_heat=duration * magnitude.sum(1) + np.abs(expected.reaction_heat.astype(float)).sum(1))
    assert actual._fields == expected._fields
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        ref = ref.astype(float)
        scale = scales.get(name, np.abs(ref))
        ratio = np.abs(value - ref) / (16 * np.finfo(np.float32).eps * (scale + 1))
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, value[index], ref[index])
    unchanged = ~fixed & ((np.asarray(capacity) == 0) | (duration[:, None] == 0))
    np.testing.assert_array_equal(actual.temperature[fixed], np.broadcast_to(target, initial.shape)[fixed])
    np.testing.assert_array_equal(actual.temperature[unchanged], initial[unchanged])
    np.testing.assert_array_equal(actual.reaction_heat[~fixed], 0)
    np.testing.assert_array_equal(actual.unabsorbed_heat[fixed | (np.asarray(capacity) > 0)], 0)
    np.testing.assert_array_equal(actual.face_power[expected.face_power == 0], 0)


def _frame(nenv):
    rng = np.random.default_rng(133)
    shape = (nenv, len(KERNEL_POINTS))
    position = KERNEL_POINTS + rng.uniform(-0.25, 0.25, (*shape, 3)).astype(np.float32)
    flux = rng.uniform(-4, 4, (nenv, len(FACES))).astype(np.float32)
    conduction = rng.uniform(-2, 2, shape).astype(np.float32)
    capacity = rng.uniform(0.5, 5, shape).astype(np.float32)
    initial = rng.uniform(2, 5, shape).astype(np.float32)
    fixed = rng.random(shape) < 0.5
    target = rng.uniform(1, 6, shape).astype(np.float32)
    target[~fixed] = np.nan
    step = rng.uniform(0.01, 0.5, nenv).astype(np.float32)
    return position, flux, conduction, capacity, initial, fixed, target, step


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_current_geometry(execute, nenv, group):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    args = _frame(nenv)
    program = fem.build(KERNEL_TETS, FACES, len(KERNEL_POINTS), G=group)
    _kernel_check(execute(program, args), FACES, args)


@pytest.mark.simulator
@pytest.mark.parametrize('indices', [[0], [1], [4, 3, 0]], ids=['single', 'interior_only', 'reordered'])
def test_declared_subset(execute, indices):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    position, flux, *fields = _frame(7)
    faces = FACES[indices, ::-1]
    args = position, flux[:, indices], *fields
    _kernel_check(execute(fem.build(KERNEL_TETS, faces, 6), args), faces, args)


@pytest.mark.simulator
def test_zero_capacity_signed_heat(execute):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    args = (KERNEL_POINTS[None], 0, [-8, 6, -4, 2, 3, -1], 0, np.full((1, 6), 2, np.float32),
            [False, False, True, True, True, False], 9, 0.5)
    actual = execute(fem.build(KERNEL_TETS, FACES, 6), args)
    _kernel_check(actual, FACES, args)
    np.testing.assert_array_equal(actual.unabsorbed_heat, [[-4, 3, 0, 0, 0, -0.5]])
    np.testing.assert_array_equal(actual.reaction_heat, [[0, 0, 2, -1, -1.5, 0]])


@pytest.mark.simulator
def test_shared_commit_once(execute):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    args = (KERNEL_POINTS[None], [6, 100, 3, 4, 0], [2, -2, 0, 0, 0, 0], [2, 1, 3, 4, 0, 5],
            np.full((1, 6), 10, np.float32), [True, False, False, False, False, True], 13, 0.5)
    actual = execute(fem.build(KERNEL_TETS, FACES, 6), args)
    _kernel_check(actual, FACES, args)
    np.testing.assert_array_equal(actual.face_power, [[6, 0, 6, 6, 0]])
    np.testing.assert_array_equal(actual.reaction_heat, [[2, 0, 0, 0, 0, 15]])
    np.testing.assert_array_equal(actual.boundary_heat, [26])


@pytest.mark.simulator
def test_switch_and_collapse(execute):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    program = fem.build(KERNEL_TETS, FACES, 6)
    position = np.tile(KERNEL_POINTS, (7, 1, 1))
    position[1::2, 3] = position[1::2, 0]
    fixed = np.indices((7, 6)).sum(0) % 2 == 0
    initial = np.full((7, 6), 3, np.float32)
    for flux, mask, target in ((-6, fixed, 7), (0, ~fixed, -2), (3, fixed, 1)):
        args = position, flux, 2, [0, 0, 1, 2, 4, 8], initial, mask, target, 0.25
        actual = execute(program, args)
        _kernel_check(actual, FACES, args)
        initial = actual.temperature
        position[:, 1, 0] += 1


@pytest.mark.simulator
@pytest.mark.parametrize('faces', [FACES, FACES[:0]], ids=['zero_step', 'empty_faces'])
def test_conduction_only_or_instant_commit(execute, faces):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    args = KERNEL_POINTS[None], 4, -3, [1, 2, 0, 0, 3, 4], np.ones((1, 6), np.float32), [
        True, False, True, False, False, False,
    ], 5, 0 if len(faces) else 0.5
    _kernel_check(execute(fem.build(KERNEL_TETS, faces, 6), args), faces, args)


@pytest.mark.simulator
@pytest.mark.parametrize('faces, error', [([[0, 3, 4]], ValueError), ([[0, 3, 1], [3, 1, 0]], ValueError),
                                          ([[0, 1, 6]], IndexError)])
def test_invalid_declaration(faces, error):
    from neuron_sim.fem.thermal.fem_thermal_boundary import kernel as fem

    with pytest.raises(error):
        fem.build(KERNEL_TETS, np.array(faces), 6)
