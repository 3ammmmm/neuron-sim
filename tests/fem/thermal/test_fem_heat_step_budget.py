from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_heat_step_budget.reference import fem_heat_step_budget
from neuron_sim.fem.thermal.fem_heat_step_budget.reference import fem_heat_step_budget as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    error = abs(actual.astype(np.float64) - expected)
    limit = 16 * np.finfo(dtype).eps * (abs(expected) + 1)
    assert np.all(error <= limit), np.max(error / limit)


def _dense(reference, tets, axes, conductivity):
    matrix = np.zeros((len(reference), len(reference)))
    elements = []
    for nodes, frame, principal in zip(tets, axes, conductivity, strict=True):
        homogeneous = np.column_stack((np.ones(4), reference[nodes]))
        gradient = np.linalg.solve(homogeneous, np.eye(4))[1:]
        tensor = frame.astype(float) @ np.diag(principal) @ frame.T
        local = abs(np.linalg.det(homogeneous)) / 6 * (gradient.T @ tensor @ gradient)
        matrix[np.ix_(nodes, nodes)] += local
        elements.append(local)
    return np.array(elements), matrix


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_rotated_materials(dtype, nenv):
    rng = np.random.default_rng(52052)
    reference = np.array([[0, 0, 0], [2, .25, 0], [0, 1, .25], [.5, 0, 1], [1, 1, -1], [5, 2, 1]], dtype)
    tets = np.array([[0, 1, 2, 3], [2, 4, 0, 1]])
    angles = rng.uniform(-3, 3, (nenv, 2))
    axes = np.tile(np.eye(3, dtype=dtype), (nenv, 2, 1, 1))
    axes[..., 0, 0] = axes[..., 1, 1] = np.cos(angles)
    axes[..., 1, 0] = np.sin(angles)
    axes[..., 0, 1] = -np.sin(angles)
    conductivity = rng.uniform(.1, 5, (nenv, 2, 3)).astype(dtype)
    capacity = rng.uniform(.25, 3, (nenv, 6)).astype(dtype)
    fixed = rng.random(capacity.shape) < .25
    fixed[:, 1] = False
    dt = rng.uniform(.2, 3, nenv).astype(dtype)
    budget = rng.integers(1, 8, nenv, dtype=np.int32)
    result = fem_heat_step_budget(reference, tets, axes, conductivity, capacity, dt, budget, fixed=fixed)
    np.testing.assert_array_equal(result.invalid_tets, [False, False])
    for env in range(nenv):
        elements, matrix = _dense(reference, tets, axes[env], conductivity[env])
        matrix[fixed[env], :] = 0
        matrix[:, fixed[env]] = 0
        mass = capacity[env].astype(float)
        rows = abs(matrix / mass[:, None]).sum(axis=1)
        bound = rows.max()
        stable = 2 / bound
        count = int(np.ceil(float(dt[env]) / stable))
        _reference_check(result.element_matrix[env], elements, dtype)
        _reference_check(result.row_abs_sum[env], rows, dtype)
        _reference_check(result.spectral_bound[env], bound, dtype)
        _reference_check(result.stable_dt[env], stable, dtype)
        _reference_check(result.substep_dt[env], float(dt[env]) / count, dtype)
        assert result.required_substeps[env] == count
        assert result.substeps[env] == min(count, budget[env])
        assert result.insufficient[env] == (count > budget[env])
        assert result.substep_dt[env] <= result.stable_dt[env]
        if dtype == np.float64:
            symmetric = matrix / np.sqrt(np.outer(mass, mass))
            largest = np.linalg.eigvalsh(symmetric)[-1]
            assert largest > 0
            eps = 16 * np.finfo(dtype).eps
            assert largest - result.spectral_bound[env] <= eps * (largest + 1)
            assert result.stable_dt[env] - 2 / largest <= eps * (2 / largest + 1)


def _unit(dtype, **kwargs):
    inputs = dict(reference=np.eye(4, 3, -1, dtype=dtype), tets=np.arange(4)[None], axes=np.eye(3),
                  conductivity=6, nodal_capacity=np.ones((1, 4), dtype), dt=1, max_substeps=3)
    return fem_heat_step_budget(**(inputs | kwargs))


def test_shared_face_accumulates_both_neighbors(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    result = _unit(dtype, reference=reference, tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                   nodal_capacity=np.ones((1, 5), dtype))
    np.testing.assert_array_equal(result.row_abs_sum, [[12, 4, 4, 2, 2]])
    np.testing.assert_array_equal(result.required_substeps, [6])
    np.testing.assert_array_equal(result.substeps, [3])
    np.testing.assert_array_equal(result.insufficient, [True])
    _reference_check(result.substep_dt, np.array([1 / 6]), dtype)


def test_shared_entries_cancel_before_absolute_value(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, -1]], dtype)
    result = _unit(dtype, reference=reference, tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                   nodal_capacity=np.ones((1, 5), dtype), fixed=[False, False, True, True, True])
    np.testing.assert_array_equal(result.element_matrix[0, :, 0, 1], [-1, 1])
    np.testing.assert_array_equal(result.row_abs_sum, [[9, 3, 0, 0, 0]])


def test_fixed_and_zero_capacity_remove_columns_not_diagonal(dtype):
    result = _unit(dtype, fixed=[False, True, False, False], nodal_capacity=np.array([[2, 1, 0, 4]], dtype))
    np.testing.assert_array_equal(result.row_abs_sum, [[2, 0, 0, .5]])
    np.testing.assert_array_equal(result.stable_dt, [1])
    np.testing.assert_array_equal(result.required_substeps, [1])


def test_budget_prefix(dtype):
    result = _unit(dtype, nodal_capacity=np.ones((5, 4), dtype), dt=[0, 1, 1, 1, 1.25], max_substeps=[0, 0, 2, 3, 5])
    np.testing.assert_array_equal(result.required_substeps, [0, 3, 3, 3, 4])
    np.testing.assert_array_equal(result.substeps, [0, 0, 2, 3, 4])
    np.testing.assert_array_equal(result.insufficient, [False, True, True, False, False])
    _reference_check(result.substep_dt, np.array([0, 0, 1 / 3, 1 / 3, .3125]), dtype)


@pytest.mark.parametrize('case', ['insulated', 'fixed', 'empty', 'degenerate', 'no_nodes'])
def test_unrestricted(dtype, case):
    inputs = {
        'insulated': dict(conductivity=0),
        'fixed': dict(fixed=True),
        'empty': dict(tets=np.empty((0, 4), int)),
        'degenerate': dict(tets=np.array([[0, 1, 2, 1]])),
        'no_nodes': dict(tets=np.empty((0, 4), int), reference=np.empty((0, 3), dtype),
                         nodal_capacity=np.empty((1, 0), dtype)),
    }
    result = _unit(dtype, **inputs[case])
    np.testing.assert_array_equal(result.invalid_tets, case == 'degenerate')
    if case != 'fixed':
        np.testing.assert_array_equal(result.element_matrix, 0)
    np.testing.assert_array_equal(result.row_abs_sum, 0)
    np.testing.assert_array_equal(result.spectral_bound, [0])
    np.testing.assert_array_equal(result.stable_dt, [np.inf])
    np.testing.assert_array_equal(result.substeps, [1])
    np.testing.assert_array_equal(result.substep_dt, [1])
    np.testing.assert_array_equal(result.insufficient, [False])


@pytest.mark.parametrize('inputs', [dict(axes=np.ones((3, 3))), dict(conductivity=-1), dict(dt=np.nan),
                                    dict(max_substeps=-1), dict(nodal_capacity=-np.ones((1, 4)))])
def test_invalid_inputs(inputs):
    with pytest.raises(ValueError):
        _unit(np.float64, **inputs)


UNIT = np.eye(4, 3, -1, dtype=np.float32)
IDENTITY = np.eye(3, dtype=np.float32)
TET = np.arange(4)[None]
SHARED = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])


def _kernel_check(actual, expected):
    assert actual._fields == expected._fields
    for name in expected._fields:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype and got.shape == ref.shape
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=name)
        target = ref[finite].astype(np.float64)
        ratio = abs(got[finite] - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak, ratio.argmax())
        if name != 'element_matrix':
            np.testing.assert_array_equal(got[ref == 0], 0, err_msg=name)
    np.testing.assert_array_equal(actual.element_matrix[:, expected.invalid_tets], 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.fem.thermal.fem_heat_step_budget import kernel as heat
    from neuron_sim.runtime.conv import CAPACITY

    def evaluate(reference=UNIT, tets=TET, *, axes=IDENTITY, conductivity=6, capacity=None, dt=1, budget=3,
                 fixed=False, group=1):
        if capacity is None:
            capacity = np.ones((1, len(reference)), np.float32)
        program = heat.build(reference, tets, G=group)
        assert program.reads == ('axes', 'conductivity', 'nodal_capacity', 'dt', 'max_substeps', 'fixed')
        assert 0 < program.sbuf_peak <= CAPACITY
        launches = []

        def launch(*args):
            launches.append(len(launches))
            if request.param == 'nki':
                return program.simulate_batch(*args)
            compiler = compiled.namespace()
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, batch = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
            return batch

        args = axes, conductivity, capacity, dt, budget
        actual = program.run(*args, fixed=fixed, launch=launch)
        assert len(launches) == 1 + (len(capacity) - 1) // (128 * group)
        expected = numpy_ref(reference, tets, *args, fixed=fixed)
        _kernel_check(actual, expected)
        return actual

    return evaluate


def test_shared_face(run):
    reference = np.vstack((UNIT, np.array([0, 0, -1], np.float32)))
    result = run(reference, SHARED)
    np.testing.assert_array_equal(result.row_abs_sum, [[12, 4, 4, 2, 2]])
    np.testing.assert_array_equal(result.required_substeps, [6])
    np.testing.assert_array_equal(result.substeps, [3])


def test_signed_cancellation(run):
    reference = np.vstack((UNIT, np.array([1, -2, -1], np.float32)))
    result = run(reference, SHARED, fixed=[False, False, True, True, True])
    np.testing.assert_array_equal(result.element_matrix[0, :, 0, 1], [-1, 1])
    np.testing.assert_array_equal(result.row_abs_sum, [[9, 3, 0, 0, 0]])


def test_inactive_nodes(run):
    capacity = np.array([[2, 1, 0, 4], [0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]], np.float32)
    fixed = np.array([[False, True, False, False], [False] * 4, [True] * 4, [False] * 4])
    result = run(capacity=capacity, fixed=fixed)
    np.testing.assert_array_equal(result.row_abs_sum, [[2, 0, 0, .5], [0, 1, 1, 1], [0] * 4, [0] * 4])
    np.testing.assert_array_equal(result.stable_dt, [1, 2, np.inf, np.inf])


def test_insulated_and_degenerate(run):
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 1]])
    result = run(tets=tets, conductivity=[[0, 0, 0], [1e6, 2e6, 3e6]], dt=3.5)
    np.testing.assert_array_equal(result.invalid_tets, [False, True])
    np.testing.assert_array_equal(result.stable_dt, [np.inf])
    np.testing.assert_array_equal(result.substep_dt, [3.5])


def test_prefix_budget(run):
    result = run(capacity=np.ones((7, 4), np.float32), dt=[0, 1, 1, 1, 1.25, .1, 2.5], budget=[0, 0, 2, 3, 5, 1, 2])
    np.testing.assert_array_equal(result.required_substeps, [0, 3, 3, 3, 4, 1, 8])
    np.testing.assert_array_equal(result.substeps, [0, 0, 2, 3, 4, 1, 2])
    np.testing.assert_array_equal(result.insufficient, [False, True, True, False, False, False, True])


def test_large_budgets(run):
    limits = np.array([2**24 + 1, 2**32 - 1, 2**32, 2**32 + 1, 2**48 - 1, 2**63 - 1])
    result = run(capacity=np.ones((6, 4), np.float32), conductivity=2, budget=limits,
                 dt=[2**32] * 4 + [2**48] * 2)
    np.testing.assert_array_equal(result.substeps, [2**24 + 1, 2**32 - 1, 2**32, 2**32, 2**48 - 1, 2**48])


def _frame(envs):
    rng = np.random.default_rng(152)
    reference = np.array([[0, 0, 0], [2, .25, 0], [0, 1, .25], [.5, 0, 1], [1, 1, -1], [5, 2, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 4, 0, 1]])
    axes, _ = np.linalg.qr(rng.normal(size=(envs, 2, 3, 3)))
    capacity = rng.uniform(.25, 3, (envs, 6)).astype(np.float32)
    capacity[::3, 0] = 0
    return dict(reference=reference, tets=tets, axes=axes.astype(np.float32), capacity=capacity,
                conductivity=rng.uniform(.1, 5, (envs, 2, 3)).astype(np.float32),
                fixed=rng.random(capacity.shape) < .25, dt=rng.uniform(.2, 3, envs).astype(np.float32),
                budget=rng.integers(0, 8, envs, dtype=np.int32))


@pytest.mark.parametrize('group', [1, 2])
def test_rotated_tail(run, group):
    result = run(**_frame(129), group=group)
    assert result.spectral_bound[0] != result.spectral_bound[128]
    np.testing.assert_array_equal(result.row_abs_sum[:, -1], 0)


def test_empty_mesh(run):
    result = run(UNIT[:0], TET[:0], dt=1.25)
    np.testing.assert_array_equal(result.substeps, [1])


@pytest.mark.simulator
def test_runtime_material_and_capacity():
    from neuron_sim.fem.thermal.fem_heat_step_budget import kernel as heat

    program = heat.build(UNIT, TET)
    capacity = np.ones((7, 4), np.float32)
    conductivity = np.full((7, 1, 3), 6, np.float32)
    for index in (1, 2, 4):
        capacity[-1, 0] = index
        conductivity[0] = 6 * index
        args = np.eye(3), conductivity, capacity, 1, 3
        result = program.run(*args)
        _kernel_check(result, numpy_ref(UNIT, TET, *args))
        np.testing.assert_array_equal(result.row_abs_sum[[0, -1], 0], [6 * index, 6 / index])
