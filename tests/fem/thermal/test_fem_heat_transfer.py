"""Closed-form and dense Galerkin checks for tetrahedral heat transfer, then the same thermal frames run through
NKI and compiler-side simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_heat_transfer.reference import fem_heat_transfer
from neuron_sim.fem.thermal.fem_heat_transfer.reference import fem_heat_transfer as numpy_ref
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])
_PAIR = np.array([[3, 1, 0, 2], [2, 0, 4, 1]])
_FACES = np.array([[0, 1, 3], [0, 1, 4], [0, 2, 3], [0, 2, 4], [1, 2, 3], [1, 2, 4]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1, ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_mixed_materials(dtype, nenv):
    reference = np.array([[0, 0, 0], [2, .5, 0], [0, 1, .25], [.5, 0, 1], [0, .25, -2]], dtype)
    rng = np.random.default_rng(17017)
    temperature = rng.uniform(-2, 3, (nenv, 5)).astype(dtype)
    conductivity = rng.uniform(.2, 4, (nenv, 2)).astype(dtype)
    capacity = np.array([3, 7], dtype)
    flux = rng.uniform(-2, 2, (nenv, 6)).astype(dtype)
    convection = rng.uniform(0, 2, (nenv, 6)).astype(dtype)
    ambient = rng.uniform(-1, 2, (nenv, 1)).astype(dtype)
    fixed = rng.random((nenv, 5)) < .25
    dt = rng.uniform(.001, .02, nenv).astype(dtype)
    result = fem_heat_transfer(reference, _PAIR, conductivity, capacity, temperature, dt,
                               heat_flux=flux, convection=convection, ambient=ambient, fixed=fixed)
    np.testing.assert_array_equal(np.sort(result.faces, axis=1), _FACES)
    np.testing.assert_array_equal(result.invalid_tets, [False, False])
    assert result.invalid_tets.dtype == np.bool_
    assert all(value.dtype == dtype for value in result[2:])
    coords = reference.astype(np.float64)
    state = temperature.astype(np.float64)
    matrix = np.zeros((nenv, 5, 5))
    lumped = np.zeros(5)
    scale = np.zeros_like(state)
    for index, nodes in enumerate(_PAIR):
        affine = np.column_stack((np.ones(4), coords[nodes]))
        gradient = np.linalg.solve(affine, np.eye(4))[1:]
        volume = abs(np.linalg.det(affine)) / 6
        stiffness = conductivity[:, index, None, None].astype(float) * (volume * gradient.T @ gradient)
        terms = -stiffness * state[:, None, nodes]
        _reference_check(result.element_power[:, index], terms.sum(axis=2), abs(terms).sum(axis=2))
        matrix[:, nodes[:, None], nodes] += stiffness
        lumped[nodes] += float(capacity[index]) * volume / 4
        scale[:, nodes] += abs(terms).sum(axis=2)
    power = -np.einsum('bij,bj->bi', matrix, state)
    face_power = np.zeros((nenv, 6))
    midpoints = (1 - np.eye(3)) / 2
    for index, nodes in enumerate(_FACES):
        edges = coords[nodes[1:]] - coords[nodes[0]]
        area = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
        sampled = state[:, nodes] @ midpoints.T
        density = flux[:, index, None] + convection[:, index, None] * (ambient - sampled)
        loads = (area / 3) * density @ midpoints
        power[:, nodes] += loads
        scale[:, nodes] += abs(loads)
        face_power[:, index] = area * density.mean(axis=1)
    reaction = np.where(fixed, -power, 0)
    _reference_check(result.nodal_capacity, np.broadcast_to(lumped, state.shape))
    _reference_check(result.face_power, face_power)
    _reference_check(result.nodal_power, power, scale)
    _reference_check(result.fixed_power, reaction, np.where(fixed, scale, 0))
    _reference_check(result.boundary_power, face_power.sum(1) + reaction.sum(1),
                     abs(face_power).sum(1) + abs(reaction).sum(1))
    _reference_check(result.temperature, state + dt[:, None] * (power + reaction) / lumped)
    np.testing.assert_array_equal(result.temperature[fixed], temperature[fixed])
    np.testing.assert_array_equal(result.fixed_power[~fixed], 0)


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [1, 0, 2, 3], [3, 1, 2, 0]])
def test_linear_field(dtype, order):
    reference = np.array(_UNIT, dtype) * [dtype(1), dtype(2), dtype(3)]
    temperature = (10 + reference @ np.array([2, -4, 3], dtype))[None]
    result = fem_heat_transfer(reference, np.array([order]), 2, 8, temperature, .5)
    power = np.array([[2, -4, 4, -2]], dtype)
    np.testing.assert_array_equal(result.element_power[:, 0], power[:, order])
    np.testing.assert_array_equal(result.nodal_power, power)
    np.testing.assert_array_equal(result.nodal_capacity, 2)
    np.testing.assert_array_equal(result.temperature, temperature + power / 4)


def test_balanced_linear_flux(dtype):
    reference = np.array(_UNIT, dtype)
    temperature = np.array([[9, 10, 11, 6]], dtype)
    result = fem_heat_transfer(reference, _TET, 6, 24, temperature, .125, heat_flux=[18, -12, -6, 0])
    np.testing.assert_array_equal(result.element_power, [[[0, -1, -2, 3]]])
    np.testing.assert_array_equal(result.face_power, [[9, -6, -3, 0]])
    np.testing.assert_array_equal(result.nodal_power, 0)
    np.testing.assert_array_equal(result.temperature, temperature)


def test_last_environment(dtype):
    reference = np.array(_UNIT, dtype)
    temperature = np.zeros((129, 4), dtype)
    temperature[-1, 3] = 8
    original = temperature.copy()
    result = fem_heat_transfer(reference, _TET, 6, 24, temperature, .25)
    np.testing.assert_array_equal(temperature, original)
    np.testing.assert_array_equal(result.temperature[:-1], 0)
    np.testing.assert_array_equal(result.temperature[-1], [2, 0, 0, 6])


def test_uniform_equilibrium(dtype):
    reference = np.array(_UNIT + [[0, 0, -2]], dtype)
    temperature = np.full((7, 5), 312.1, dtype)
    result = fem_heat_transfer(reference, _PAIR, [4, 17], 3, temperature, .1, ambient=312.1, convection=5)
    for value in (result.element_power, result.nodal_power, result.face_power, result.boundary_power):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.temperature, temperature)


def test_insulated_conservation(dtype):
    reference = np.array(_UNIT + [[0, 0, -2]], dtype)
    temperature = np.array([[2, 1, 3, 6, 0]], dtype)
    result = fem_heat_transfer(reference, _PAIR, [6, 12], [24, 36], temperature, .125)
    capacity = np.array([4, 4, 4, 1, 3], float)
    np.testing.assert_array_equal(result.nodal_capacity, capacity[None])
    np.testing.assert_array_equal(result.boundary_power, 0)
    _reference_check(result.temperature @ capacity.astype(dtype), temperature @ capacity)
    assert result.temperature.max() < temperature.max()
    assert result.temperature.min() > temperature.min()


@pytest.mark.parametrize('flux', [-6, 6])
def test_flux_and_thermostat(dtype, flux):
    temperature = np.array([[4, 2, 2, 2]], dtype)
    result = fem_heat_transfer(np.array(_UNIT, dtype), _TET, 6, 24, temperature, .25,
                               heat_flux=[flux, 0, 0, 0], fixed=[True, False, False, False])
    np.testing.assert_array_equal(result.face_power, [[flux / 2, 0, 0, 0]])
    np.testing.assert_array_equal(result.fixed_power, [[6 - flux / 6, 0, 0, 0]])
    np.testing.assert_array_equal(result.boundary_power, [6 + flux / 3])
    np.testing.assert_array_equal(result.temperature, [[4, 2.5 + flux / 24, 2.5 + flux / 24, 2.5]])


def test_consistent_convection(dtype):
    temperature = np.array([[1, 4, 7, 12]], dtype)
    result = fem_heat_transfer(np.array(_UNIT, dtype), _TET, 0, 24, temperature, .25,
                               convection=[24, 0, 0, 0], ambient=4)
    np.testing.assert_array_equal(result.nodal_power, [[3, 0, -3, 0]])
    np.testing.assert_array_equal(result.boundary_power, 0)
    np.testing.assert_array_equal(result.temperature, [[1.75, 4, 6.25, 12]])


def test_degenerate_neighbors(dtype):
    reference = np.array(_UNIT + [[1, 1, 0]], dtype)
    tets = np.array([[0, 1, 2, 4], [0, 1, 2, 3], [4, 1, 1, 3]])
    temperature = np.array([[1, 2, 3, 4, -0.]], dtype)
    with np.errstate(all='raise'):
        result = fem_heat_transfer(reference, tets, [np.nan, 6, np.nan], [0, 24, 0], temperature, .5,
                                   heat_flux=[6, 0, 0, 0])
    np.testing.assert_array_equal(result.invalid_tets, [True, False, True])
    np.testing.assert_array_equal(result.element_power[:, [0, 2]], 0)
    np.testing.assert_array_equal(result.nodal_capacity, [[1, 1, 1, 1, 0]])
    np.testing.assert_array_equal(result.nodal_power, [[7, 0, -1, -3, 0]])
    assert np.signbit(result.temperature[0, 4])


@pytest.mark.parametrize('count', [0, 1])
def test_no_active_elements(dtype, count):
    temperature = np.arange(8, dtype=dtype).reshape(2, 4)
    result = fem_heat_transfer(np.zeros((4, 3), dtype), _TET[:count], 3, 2, temperature, .1, heat_flux=6)
    assert result.face_power.shape == (2, 0)
    assert result.element_power.shape == (2, count, 4)
    np.testing.assert_array_equal(result.invalid_tets, np.ones(count, bool))
    np.testing.assert_array_equal(result.nodal_capacity, 0)
    np.testing.assert_array_equal(result.temperature, temperature)


def test_zero_step_and_all_fixed(dtype):
    temperature = np.arange(8, dtype=dtype).reshape(2, 4)
    result = fem_heat_transfer(np.array(_UNIT, dtype), _TET, 6, 24, temperature, [0, 1],
                               fixed=[[False], [True]], heat_flux=[6, 0, 0, 0])
    np.testing.assert_array_equal(result.temperature, temperature)
    np.testing.assert_array_equal(result.boundary_power, [3, 0])
    np.testing.assert_array_equal(result.fixed_power[1], -result.nodal_power[1])


@pytest.mark.parametrize('bad', [dict(conductivity=-1), dict(heat_capacity=0), dict(dt=-1),
                                 dict(convection=-1), dict(heat_flux=np.inf)])
def test_invalid_inputs(dtype, bad):
    parameters = dict(conductivity=1, heat_capacity=2, dt=.1, temperature=np.zeros((1, 4), dtype))
    with pytest.raises(ValueError):
        fem_heat_transfer(np.array(_UNIT, dtype), _TET, **(parameters | bad))


REFERENCE = np.array([[0, 0, 0], [2, .5, 0], [0, 1, .25], [.5, 0, 1], [0, .25, -2], [4, 1, 0]], np.float32)
PAIR = np.array([[3, 1, 0, 2], [2, 0, 4, 1]], np.int32)
UNIT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    def execute(program, *args, **kwargs):
        assert 0 < program.sbuf_peak <= CAPACITY
        if request.param == 'nki':
            with simulator_only():
                return program.run(*args, **kwargs)
        tools = compiled.namespace()

        def launch(*inputs):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert tools['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            return outputs

        return program.run(*args, **kwargs, launch=launch)

    return execute


def _kernel_check(actual, expected, state, dt, fixed):
    np.testing.assert_array_equal(actual.invalid_tets, expected.invalid_tets, strict=True)
    np.testing.assert_array_equal(actual.faces, expected.faces, strict=True)
    for name in expected._fields[2:]:
        result = getattr(actual, name)
        truth = getattr(expected, name).astype(np.float64)
        assert result.shape == truth.shape and result.dtype == np.float32
        scale = abs(truth)
        if name == 'boundary_power':
            scale = abs(expected.face_power).sum(1, dtype=float) + abs(expected.fixed_power).sum(1, dtype=float)
        error = abs(result - truth)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert ratio.max(initial=0) <= 1, name
    frozen = fixed | (expected.nodal_capacity == 0) | (np.broadcast_to(dt, (len(state),))[:, None] == 0)
    np.testing.assert_array_equal(actual.temperature[frozen].view(np.uint32), state[frozen].view(np.uint32))
    np.testing.assert_array_equal(actual.element_power[:, expected.invalid_tets], 0)
    np.testing.assert_array_equal(actual.fixed_power[~np.broadcast_to(fixed, state.shape)], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('scenario', ['uniform', 'linear', 'balanced', 'flux', 'convection', 'fixed', 'zero_step'])
def test_unit(run, scenario):
    from neuron_sim.fem.thermal.fem_heat_transfer import kernel as heat

    tets = np.array([[0, 1, 2, 3]])
    state = np.array([[9, 10, 11, 6]], np.float32)
    boundary = {}
    dt = .125
    if scenario == 'uniform':
        state.fill(300)
    elif scenario == 'balanced':
        boundary.update(heat_flux=[18, -12, -6, 0])
    elif scenario == 'flux':
        boundary.update(heat_flux=-2)
    elif scenario == 'convection':
        boundary.update(convection=[1, 2, 0, 3], ambient=10)
    elif scenario == 'fixed':
        boundary.update(fixed=[True, False, True, False], heat_flux=1)
    elif scenario == 'zero_step':
        dt = 0
    args = (6, 24, state, dt)
    actual = run(heat.build(UNIT, tets), *args, **boundary)
    _kernel_check(actual, numpy_ref(UNIT, tets, *args, **boundary), state, dt, boundary.get('fixed', False))
    if scenario in ('uniform', 'balanced'):
        np.testing.assert_array_equal(actual.nodal_power, 0)
        np.testing.assert_array_equal(actual.temperature, state)
    if scenario != 'uniform':
        np.testing.assert_array_equal(actual.element_power, [[[0, -1, -2, 3]]])
    np.testing.assert_array_equal(actual.nodal_capacity, 1)


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (128, 1), (129, 1), (129, 2)])
def test_mixed_materials(run, count, group):
    from neuron_sim.fem.thermal.fem_heat_transfer import kernel as heat

    rng = np.random.default_rng(117 + count)
    state = rng.uniform(-2, 3, (count, 6)).astype(np.float32)
    state[:, -1] = -0.
    dt = rng.uniform(.001, .02, count).astype(np.float32)
    fixed = rng.random(state.shape) < .25
    args = (rng.uniform(.2, 4, (count, 2)), [3, 7], state, dt)
    boundary = dict(heat_flux=rng.uniform(-2, 2, (count, 6)), convection=rng.uniform(0, 2, (count, 6)),
                    ambient=rng.uniform(-1, 2, (count, 1)), fixed=fixed)
    program = heat.build(REFERENCE, PAIR, G=group)
    actual = run(program, *args, **boundary)
    _kernel_check(actual, numpy_ref(REFERENCE, PAIR, *args, **boundary), state, dt, fixed)
    assert actual.faces.shape == (6, 3)
    assert not np.any(np.all(np.sort(actual.faces) == [0, 1, 2], axis=1))


@pytest.mark.simulator
@pytest.mark.parametrize('tets', [np.array([[0, 1, 2, 5], [0, 1, 1, 4]]),
                                  np.array([[0, 1, 2, 5], [3, 2, 1, 0]]),
                                  np.empty((0, 4), np.int32), np.vstack((PAIR[0], PAIR[0]))],
                         ids=['degenerate', 'partial', 'empty', 'no_exterior'])
def test_topology(run, tets):
    from neuron_sim.fem.thermal.fem_heat_transfer import kernel as heat

    state = np.arange(12, dtype=np.float32).reshape(2, 6)
    invalid = (tets == 5).any(1) | (tets[:, 1] == tets[:, 2])
    args = (np.where(invalid, np.nan, 1), np.where(invalid, 0, 2), state, .01)
    actual = run(heat.build(REFERENCE, tets), *args, heat_flux=2)
    _kernel_check(actual, numpy_ref(REFERENCE, tets, *args, heat_flux=2), state, .01, False)
    np.testing.assert_array_equal(actual.invalid_tets, invalid)


@pytest.mark.simulator
def test_frames(run):
    from neuron_sim.fem.thermal.fem_heat_transfer import kernel as heat

    program = heat.build(REFERENCE, PAIR)
    state = np.arange(42, dtype=np.float32).reshape(7, 6) / 16
    trajectory = state.copy()
    for frame in range(3):
        fixed = (np.indices(state.shape).sum(axis=0) + frame) % 4 == 0
        material = ([1 + frame, 2], [4, 5 + frame])
        boundary = dict(heat_flux=frame - 1, convection=frame * .5, ambient=3 - frame, fixed=fixed)
        actual = run(program, *material, state, .01, **boundary)
        expected = numpy_ref(REFERENCE, PAIR, *material, state, .01, **boundary)
        _kernel_check(actual, expected, state, .01, fixed)
        trajectory = numpy_ref(REFERENCE, PAIR, *material, trajectory, .01, **boundary).temperature
        assert (abs(actual.temperature - trajectory) <= 16 * np.finfo(np.float32).eps * (1 + abs(trajectory))).all()
        state = actual.temperature
