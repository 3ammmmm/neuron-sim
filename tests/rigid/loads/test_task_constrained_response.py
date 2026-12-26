"""Independent augmented-system checks for directional response, then both simulators executing the same dimension-specialized task response kernel.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.rigid.loads.task_constrained_response import reference as response
from neuron_sim.rigid.loads.task_constrained_response import reference as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(monkeypatch, dtype):
    from tests.support.mujoco_reference import metrics

    field = 'solve_m_residual'
    floor, tol = metrics.Tolerances.load().lookup('solve_m', field, np.dtype(dtype).name)

    def compare(mass, task, jac, reg, active):
        result = response.run(mass, task, jac, reg, active)
        assert result.valid.all()
        assert result.valid.dtype == result.reachable.dtype == bool
        assert np.all(result.efc_force[~active] == 0)
        matrices, loads, rows, diagonal = (value.astype(np.float64) for value in (mass, task, jac, reg))
        free = np.linalg.solve(matrices, loads[..., None])[..., 0]
        constrained = np.empty_like(free)
        force = np.zeros_like(diagonal)
        reaction = np.empty_like(free)
        for env, mask in enumerate(active):
            selected = rows[env, mask]
            system = np.block([[matrices[env], -selected.T], [selected, np.diag(diagonal[env, mask])]])
            rhs = np.r_[loads[env], np.zeros(len(selected))]
            if np.linalg.matrix_rank(system) == len(system):
                solution = np.linalg.solve(system, rhs)
            else:
                solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
            constrained[env] = solution[:task.shape[1]]
            force[env, mask] = solution[task.shape[1]:]
            reaction[env] = selected.T @ force[env, mask]
        mobility = np.sum(loads * constrained, axis=1)
        mobile = mobility > np.finfo(np.float64).eps * 64 * np.sum(loads * free, axis=1)
        effective = np.divide(1, mobility, out=np.zeros_like(mobility), where=mobile)
        np.testing.assert_array_equal(result.reachable, mobile)
        for value in (result.constrained, result.mobility, result.effective_mass):
            assert np.all(value[~mobile] == 0)
        limit = 16 * np.finfo(dtype).eps if dtype == np.float32 else 1e-12
        expected = free, force, reaction, constrained, mobility, effective
        for name, actual, reference in zip(result._fields[:6], result[:6], expected, strict=True):
            assert actual.shape == reference.shape and actual.dtype == dtype
            ratio = np.max(np.abs(actual - reference) / ((1 + np.abs(reference)) * limit), initial=0)
            assert ratio <= 1, name
        for value, rhs in [(result.free, loads), (result.constrained, loads + result.qfrc_constraint)]:
            error = metrics.backward_error(matrices, value, rhs)
            report = metrics.check_array(field, error, np.zeros_like(error), floor, tol, np.float64)
            assert report.ok, report.line()
        return result

    return compare


@pytest.mark.parametrize('rows, reg, task', [
    ([], [], [1, -2]),
    ([[0, 0]], [0], [3, 1]),
    ([[1, 0]], [0], [3, 1]),
    ([[1, 0]], [0], [3, 0]),
    ([[1, 0], [0, 1]], [0, 0], [3, 1]),
    ([[1, 2], [1, 2], [-2, -4]], [0, 0, 0], [2, 1]),
    ([[1, 2], [1, 2]], [0.5, 1], [2, 1]),
    ([[1, 0], [0, 1]], [0, 0.25], [0, 1]),
    ([[1, -1]], [0.5], [0, 0]),
    ([[1, 0]], [0.125], [3, 0]),
])
def test_direction(dtype, check, rows, reg, task):
    mass = np.array([[[3, 1], [1, 2]]], dtype=dtype)
    jac = np.array(rows, dtype=dtype).reshape(1, -1, 2)
    result = check(mass, np.array([task], dtype=dtype), jac, np.array([reg], dtype=dtype),
                   np.ones((1, len(rows)), bool))
    if not np.any(jac):
        np.testing.assert_array_equal(result.free, result.constrained)
        assert not result.qfrc_constraint.any()


def test_dynamic_mask_and_permutation(dtype, check):
    rng = np.random.default_rng(96)
    base = rng.normal(size=(129, 5, 5))
    mass = (base @ base.transpose(0, 2, 1) + 5 * np.eye(5)).astype(dtype)
    task = rng.normal(size=(129, 5)).astype(dtype)
    jac = rng.normal(size=(129, 3, 5)).astype(dtype)
    reg = rng.uniform(0.1, 1, size=(129, 3)).astype(dtype)
    reg[:, 1] = 0
    active = rng.random((129, 3)) > 0.5
    active[[0, 127, 128]] = [[False] * 3, [True] * 3, [False, True, False]]
    original = [value.copy() for value in (mass, task, jac, reg, active)]
    for mask in (active, ~active):
        result = check(mass, task, jac, reg, mask)
        empty = ~mask.any(axis=1)
        np.testing.assert_array_equal(result.constrained[empty], result.free[empty])
        order = [2, 0, 1]
        check(mass, task, jac[:, order], reg[:, order], mask[:, order])
    for value, before in zip((mass, task, jac, reg, active), original, strict=True):
        np.testing.assert_array_equal(value, before)


def test_invalid_environments(dtype, check):
    mass = np.tile(np.eye(2, dtype=dtype), (9, 1, 1))
    task = np.ones((9, 2), dtype=dtype)
    jac = mass.copy()
    reg = np.zeros((9, 2), dtype=dtype)
    active = np.tile([True, False], (9, 1))
    jac[:, 1] = np.nan
    reg[:, 1] = -np.inf
    mass[1, 0, 0] = 0
    mass[2, 1, 0] = 1
    mass[3, 1, 1] = -1
    mass[4, 0, 0] = np.nan
    task[5, 0] = np.inf
    jac[6, 0] = np.nan
    reg[7, 0] = -1
    good = np.isin(np.arange(9), [0, 8])
    inputs = mass, task, jac, reg, active
    reference = check(*(value[good] for value in inputs))
    result = response.run(*inputs)
    np.testing.assert_array_equal(result.valid, good)
    for actual, expected in zip(result, reference, strict=True):
        np.testing.assert_array_equal(actual[good], expected)
        assert not actual[~good].any()


def test_nonfinite_regularization_and_overflow(dtype, check):
    mass = np.full((4, 1, 1), 2, dtype=dtype)
    task = np.array([[1], [1], [np.finfo(dtype).max], [-1]], dtype=dtype)
    jac = np.ones_like(mass)
    reg = np.array([[0.5], [np.inf], [0.5], [0.5]], dtype=dtype)
    inputs = mass, task, jac, reg, np.ones_like(reg, dtype=bool)
    good = np.array([True, False, False, True])
    reference = check(*(value[good] for value in inputs))
    with np.errstate(all='raise'):
        result = response.run(*inputs)
    for actual, expected in zip(result, reference, strict=True):
        np.testing.assert_array_equal(actual[good], expected)
        assert not actual[~good].any()


def test_shape_contract(dtype):
    mass = np.eye(2, dtype=dtype)[None]
    task = np.ones((1, 2), dtype=dtype)
    for index, bad in enumerate([mass.astype(int), task[0], mass[:, :, :1], task.T, task]):
        args = [mass, task, mass, task, task.astype(bool)]
        args[index] = bad
        with pytest.raises(ValueError):
            response.run(*args)


def _dynamic():
    rng = np.random.default_rng(96)
    base = rng.normal(size=(129, 5, 5))
    mass = (base @ base.transpose(0, 2, 1) + 5 * np.eye(5)).astype(np.float32)
    task = rng.normal(size=(129, 5)).astype(np.float32)
    jac = rng.normal(size=(129, 3, 5)).astype(np.float32)
    reg = rng.uniform(.1, 1, size=(129, 3)).astype(np.float32)
    reg[:, 1] = 0
    active = rng.random((129, 3)) > .5
    active[[0, 127, 128]] = [[False] * 3, [True] * 3, [False, True, False]]
    return mass, task, jac, reg, active


def _cases(name):
    if name == 'tail':
        yield _dynamic()
        return
    if name == 'invalid':
        mass = np.tile(np.eye(2, dtype=np.float32), (12, 1, 1))
        task = np.ones((12, 2), np.float32)
        jac = mass.copy()
        reg = np.zeros_like(task)
        active = np.tile([True, False], (12, 1))
        jac[:, 1] = np.nan
        reg[:, 1] = -np.inf
        mass[1, 0, 0] = 0
        mass[2, 1, 0] = 1
        mass[3, 1, 1] = -1
        mass[4, 0, 0] = np.nan
        task[5, 0] = np.inf
        jac[6, 0] = np.nan
        reg[7, 0] = -1
        reg[8, 0] = np.inf
        task[9, 0] = np.finfo(np.float32).max
        mass[10] = [[1, 2], [2, 1]]
        yield mass, task, jac, reg, active
        return
    mass = np.array([[[3, 1], [1, 2]]], np.float32)
    task = np.array([[3, 1]], np.float32)
    jac = np.eye(2, dtype=np.float32)[None]
    reg = np.zeros_like(task)
    active = np.ones_like(task, bool)
    if name == 'empty':
        yield mass, task, jac[:, :0], reg[:, :0], active[:, :0]
    elif name == 'inactive':
        yield mass, task, jac * np.nan, reg - 1, ~active
    elif name == 'duplicate':
        rows = np.array([[[1, 2], [1, 2], [-2, -4]]], np.float32)
        yield mass, task, rows, np.zeros((1, 3), np.float32), np.ones((1, 3), bool)
    elif name == 'scale':
        scale = np.array([1., 1e-12, 1e12], np.float32)[:, None, None]
        rows = np.array([[[1., 0.], [1., 0.]]], np.float32) * scale
        yield (np.tile(jac, (3, 1, 1)), np.ones((3, 2), np.float32), rows,
               np.zeros((3, 2), np.float32), np.ones((3, 2), bool))
    elif name == 'locked':
        yield mass, task, jac, reg, active
        yield mass, task * 0, jac, reg, active
        yield mass, task * np.array([1, 0], np.float32), jac, reg, np.array([[True, False]])
    elif name == 'partial':
        yield mass, task, jac, reg, np.array([[True, False]])
        yield mass * 2, -task, jac[:, ::-1] * 2, reg + .25, active
    elif name == 'soft':
        yield mass, task, np.array([[[1, 2], [1, 2]]], np.float32), np.array([[.5, 1]], np.float32), active


def _compiled(program, data, directory):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in program.output_names}
    for index, args in enumerate(program.batches(data)):
        folder = directory / str(index)
        folder.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        for name, output in zip(program.output_names, outputs, strict=True):
            target = getattr(data, name)
            if target.dtype == bool:
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
            else:
                assert output.dtype == np.float32
            chunks[name].append(output.reshape(128 * program.G, *target.shape[1:]).astype(target.dtype))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _check(actual, expected, active):
    for name, reference in zip(expected._fields, expected, strict=True):
        value = getattr(actual, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference)
            continue
        np.testing.assert_array_equal(value[~expected.valid], 0)
        assert np.isfinite(value).all()
        want = reference.astype(np.float64)
        ratio = abs(value - want) / (16 * np.finfo(np.float32).eps * (abs(want) + 1))
        assert ratio.max(initial=0) <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
    np.testing.assert_array_equal(actual.efc_force[~active], 0)
    for value in (actual.constrained, actual.mobility, actual.effective_mass):
        np.testing.assert_array_equal(value[~expected.reachable], 0)
    empty = ~active.any(axis=1)
    np.testing.assert_array_equal(actual.free[empty], actual.constrained[empty])


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name', ['empty', 'inactive', 'partial', 'soft', 'locked', 'duplicate', 'scale', 'invalid',
                                  'tail'])
def test_response(device, name, tmp_path):
    from neuron_sim.rigid.loads.task_constrained_response import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    cases = list(_cases(name))
    mass, _, jac, _, _ = cases[0]
    program = kernel.build(nv=mass.shape[1], nrow=jac.shape[1])
    assert isinstance(program, _conv.Kernel) and 0 < program.sbuf_peak <= _conv.CAPACITY
    for index, args in enumerate(cases):
        expected = numpy_ref.run(*args)
        data = kernel.bind(*args)
        if device == 'nki':
            with _testing.simulator_only():
                result = program.simulate(data)
        else:
            result = _compiled(program, data, tmp_path / str(index))
        _check(result, expected, data.active)
