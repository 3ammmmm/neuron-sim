"""Closed-form tendon rows and an independent dense impulse-space sweep.

Exercise the same cold-start tendon programs at both simulation levels.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_tendon_rows.reference import solve
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _exact(result, expected, dtype):
    for index, (actual, reference) in enumerate(zip(result, expected, strict=True)):
        assert actual.dtype == (np.bool_ if index == 0 else dtype)
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize('length, initial, active, impulse, final, speed, residual', [
    (0.5, 1, [1, 0], [1.5, 0], -0.5, [1, 0], [0, 0]),
    (4.5, -1, [0, 1], [0, 1.5], 0.5, [0, 1], [0, 0]),
    (0.5, -2, [1, 0], [0, 0], -2, [4, 0], [3, 0]),
    (4.5, 2, [0, 1], [0, 0], 2, [0, 4], [0, 3]),
    (1, 2, [0, 0], [0, 0], 2, [0, 0], [0, 0]),
    (4, -2, [0, 0], [0, 0], -2, [0, 0], [0, 0]),
    (2, 0, [0, 0], [0, 0], 0, [0, 0], [0, 0]),
])
def test_stop(dtype, length, initial, active, impulse, final, speed, residual):
    result = solve(np.array([[length]], dtype), np.array([[[-2]]], dtype), np.array([[initial]], dtype),
                   np.array([[[0.5]]], dtype), np.empty((0, 1), dtype), np.empty(0, dtype),
                   np.array([[1, 4]], dtype), 1, gain=2)
    _exact(result, ([active], [impulse], [[final]], [speed], [residual]), dtype)


def test_opposite_arms_change_in_place(dtype):
    arms = np.array([[[1], [-1]]], dtype)
    inputs = (np.array([[4, 1]], dtype), arms, np.array([[1]], dtype), np.array([[[0.5]]], dtype),
              np.array([[1, -1]], dtype), np.array([1], dtype), np.tile(np.array([0, 5], dtype), (2, 1)))
    for second, impulse, final, active in [(-1, -2, -1, True), (2, -2, 2, True), (1, 0, 1, False)]:
        arms[0, 1, 0] = second
        _exact(solve(*inputs, 1), ([[active, 0, 0, 0, 0]], [[impulse, 0, 0, 0, 0]], [[final]],
                                   [[-2 if active else 0, 0, 0, 0, 0]], [[0] * 5]), dtype)


@pytest.mark.parametrize('rounds, impulse, final, residual', [
    (0, [0, 0], 0, [-1, -3]), (1, [1, 2], 3, [2, 0]), (2, [0, 3], 3, [2, 0]),
])
def test_shared_velocity_and_release(dtype, rounds, impulse, final, residual):
    result = solve(np.zeros((1, 2), dtype), np.ones((1, 2, 1), dtype), np.zeros((1, 1), dtype),
                   np.ones((1, 1, 1), dtype), np.empty((0, 2), dtype), np.empty(0, dtype),
                   np.array([[1, 5], [3, 6]], dtype), rounds)
    _exact(result, ([[1, 0, 1, 0]], [[impulse[0], 0, impulse[1], 0]], [[final]],
                    [[final, 0, final, 0]], [[residual[0], 0, residual[1], 0]]), dtype)


def test_weighted_coupling_at_margin(dtype):
    result = solve(np.array([[2, 3]], dtype), np.array([[[1, 1], [1, -1]]], dtype),
                   np.array([[1, -1]], dtype), np.eye(2, dtype=dtype)[None], np.array([[2, -1]], dtype),
                   np.array([4], dtype), np.array([[1, 6], [0, 4]], dtype), 1, margin=1)
    _exact(result, ([[1, 0, 0, 0, 0]], [[0.5, 0, 0, 0, 0]], [[1.5, 0.5]],
                    [[3, 0, 0, 0, 0]], [[0] * 5]), dtype)


def test_overlapping_margins(dtype):
    result = solve(np.array([[2]], dtype), np.ones((1, 1, 1), dtype), np.zeros((1, 1), dtype),
                   np.ones((1, 1, 1), dtype), np.empty((0, 1), dtype), np.empty(0, dtype),
                   np.array([[1, 4]], dtype), 1, margin=np.array([[1.5, 3]], dtype))
    _exact(result, ([[1, 1]], [[0.5, 1.5]], [[-1]], [[-1, 1]], [[-1.5, 0]]), dtype)


def test_fixed_dof(dtype):
    with np.errstate(all='raise'):
        result = solve(np.array([[0, 3]], dtype), np.eye(2, dtype=dtype)[None], np.array([[7, 1]], dtype),
                       np.diag(np.array([0, 1], dtype))[None], np.array([[1, 0]], dtype), np.ones(1, dtype),
                       np.array([[1, 2], [-np.inf, 2]], dtype), 3)
    _exact(result, ([[0, 0, 0, 0, 1]], [[0, 0, 0, 0, 2]], [[7, -1]], [[0, 0, 0, 0, 1]], [[0] * 5]), dtype)


def test_empty(dtype):
    empty = np.empty((7, 0), dtype)
    velocity = np.ones((7, 2), dtype)
    result = solve(empty, np.empty((7, 0, 2), dtype), velocity, np.zeros((7, 2, 2), dtype),
                   np.empty((0, 0), dtype), np.empty(0, dtype), np.empty((0, 2), dtype), 3)
    _exact(result, (empty, empty, velocity, empty, empty), dtype)


def _dense(inputs, rounds):
    lengths, arms, initial, inverse, coupling, target, bounds = (field.astype(float) for field in inputs)
    basis = np.eye(len(bounds))
    transform = np.vstack([*coupling, *(side for axis in basis for side in (axis, -axis))])
    offsets = np.r_[target, (bounds * [1, -1]).ravel()]
    results = []
    for length, arm, velocity, mass_inv in zip(lengths, arms, initial, inverse, strict=True):
        gap = transform @ length - offsets
        free = transform @ (arm @ velocity)
        matrix = transform @ (arm @ mass_inv @ arm.T) @ transform.T
        active = (np.arange(len(gap)) < len(target)) | (gap < 0)
        active &= matrix.diagonal() > 0
        impulse = np.zeros_like(gap)
        for _ in range(rounds):
            for row in np.flatnonzero(active):
                impulse[row] = 0
                value = -(matrix[row] @ impulse + free[row] + gap[row]) / matrix[row, row]
                impulse[row] = value if row < len(target) else max(0, value)
        final = velocity + mass_inv @ (arm.T @ (transform.T @ impulse))
        speed = free + matrix @ impulse
        terms = np.abs(matrix) @ np.abs(impulse) + np.abs(free + gap)
        results.append((active, impulse, final, speed * active, (speed + gap) * active, terms))
    return tuple(np.stack(field) for field in zip(*results, strict=True))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 2, 3, 5])
def test_dense_prefix(dtype, nenv, rounds):
    rng = np.random.default_rng(315)
    lengths = rng.integers(1, 17, (nenv, 3)).astype(dtype) / 4
    lengths[-1] = [0.5, 4, 1]
    arms = np.tile(np.array([[1, 0], [0, 1], [-1, 0]], dtype), (nenv, 1, 1))
    arms[1::2] *= -1
    initial = rng.integers(-8, 9, (nenv, 2)).astype(dtype) / 8
    inverse = np.tile(np.array([[1, 0.5], [0.5, 1]], dtype), (nenv, 1, 1))
    if dtype == np.float32:
        arms *= rng.uniform(0.9, 1.1, arms.shape).astype(dtype)
        inverse[:, 0, 0] = rng.uniform(0.8, 1.2, nenv)
    inputs = (lengths, arms, initial, inverse, np.array([[1, -1, 0], [0, 1, 1]], dtype),
              np.array([0.25, 3], dtype), np.array([[1, 3], [0.5, 2], [1.5, 3.5]], dtype))
    for field in inputs:
        field.flags.writeable = False
    *expected, terms = _dense(inputs, rounds)
    actual = solve(*inputs, rounds)
    if dtype == np.float64:
        _exact(actual, expected, dtype)
        return
    np.testing.assert_array_equal(actual[0], expected[0], strict=True)
    names = ('impulse', 'qvel', 'efc_vel', 'residual')
    for name, value, reference in zip(names, actual[1:], expected[1:], strict=True):
        assert value.dtype == dtype
        if name != 'qvel':
            np.testing.assert_array_equal(value[~expected[0]], 0)
        scale = (1 + terms) * max(rounds, 1) if name == 'residual' else 1 + np.abs(reference)
        ratio = np.abs(value - reference) / (scale * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1


CASES = [(1, 0, 1), (1, 0, 2), (2, 1, 0), (2, 1, 3)]
LIMIT = 16 * np.finfo(np.float32).eps


def _frame(nenv, nv, neq):
    rng = np.random.default_rng(150 + nenv)
    rows = neq + 4
    data = SimpleNamespace(nenv=nenv, ten_length=np.zeros((nenv, 2), np.float32),
                           ten_J=np.ones((nenv, 2, nv), np.float32), qvel=np.zeros((nenv, nv), np.float32),
                           inv_mass=np.tile(np.eye(nv, dtype=np.float32), (nenv, 1, 1)),
                           tendon_range=np.tile(np.array([[1, 5], [3, 6]], np.float32), (nenv, 1, 1)),
                           margin=np.zeros((nenv, 2, 2), np.float32), gain=np.ones((nenv, 1), np.float32),
                           coupling=np.empty((nenv, neq, 2), np.float32), target=np.empty((nenv, neq), np.float32),
                           impulse=np.full((nenv, rows), np.nan, np.float32))
    if neq:
        data.coupling[:] = [1., -.5]
        data.target[:] = .75
        data.ten_J[:] = [[1., .25], [-.5, 1.]]
        data.inv_mass[:] = [[1., .125], [.125, .75]]
        data.qvel[:] = rng.uniform(-1, 1, data.qvel.shape)
        data.ten_length[:] = rng.uniform(-.5, .5, data.ten_length.shape)
        data.tendon_range[:] = [[-np.inf, -.75], [.25, np.inf]]
        data.margin[:] = [[.125, .25], [.125, .5]]
        data.gain[:] = rng.uniform(.5, 1.5, data.gain.shape)
    if nenv > 1:
        data.inv_mass[1] = 0
        data.ten_J[2, 1] = 0
        data.tendon_range[3] = [-np.inf, np.inf]
        data.tendon_range[4] = [-1., 1.]
        data.margin[4] = [1.75, 1.5]
        data.ten_length[5] = 0
        data.tendon_range[5] = [-1., 1.]
        data.margin[5] = 1.
        data.ten_J[-1] *= -1.5
        data.qvel[-1] = .375
    return data


def _check(data, steps, actual):
    expected = solve(data.ten_length, data.ten_J, data.qvel, data.inv_mass, data.coupling[0], data.target[0],
                     data.tendon_range, steps, margin=data.margin, gain=data.gain)
    active, _, _, speed, _ = expected
    np.testing.assert_array_equal(actual[0], active)
    np.testing.assert_array_equal(actual[2][~active.any(axis=1)], data.qvel[~active.any(axis=1)])
    neq = data.target.shape[1]
    assert (actual[1][:, neq:] >= 0).all()
    if not neq:
        side = int(active[0, 1])
        scale = abs(data.ten_J[0, 0, 0])
        forces = [1, 2] if steps == 1 else [0, 3]
        np.testing.assert_array_equal(actual[1][0, side::2], np.array(forces) / scale**2)
        np.testing.assert_array_equal(actual[2][0], [3 / scale])
    if not steps:
        np.testing.assert_array_equal(actual[1], 0.)
        np.testing.assert_array_equal(actual[2], data.qvel)
    for name, result, target in zip(('impulse', 'qvel', 'efc_vel', 'residual'), actual[1:], expected[1:], strict=True):
        assert np.isfinite(result).all()
        if name != 'qvel':
            np.testing.assert_array_equal(result[~active], 0.)
        values = target.astype(np.float64)
        scale = 1 + abs(values)
        if name == 'residual':
            terms = speed.astype(np.float64)
            scale = max(1, steps) * (1 + abs(terms) + abs(values - terms))
        ratio = abs(result - values) / (LIMIT * scale)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst)


def _compiled(kernel, args, folder):
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        program = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert program.target == 'trn2'
        return program

    folder.mkdir()
    with patch.object(driver, '_compile_bir_to_neff', observe):
        outputs, seconds, counts = compile_program(kernel, args, folder)
    stats = resources(folder)
    assert counts['TENSOR_TENSOR'] > 0
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
    return outputs


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('nv,neq,steps', CASES)
def test_tendon_rows(level, nenv, nv, neq, steps, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_tendon_rows import kernel as pgs_tendon_rows

    kernel = pgs_tendon_rows.build(ntendon=2, nv=nv, neq=neq, iterations=steps)
    assert isinstance(kernel, _conv.Kernel) and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.writes == ('active', 'impulse', 'qvel', 'efc_vel', 'residual')
    data = _frame(nenv, nv, neq)
    previous = None
    for frame in range(2 if nenv == 7 else 1):
        if frame:
            data.impulse[:] = previous[1]
            data.ten_J *= -2.
            data.tendon_range[:] = [[-5., -1.], [-6., -3.]]
            if neq:
                data.coupling[:] = [-.25, 1.]
                data.target[:] = -.5
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            stale = args[kernel.input_names.index('impulse')]
            np.testing.assert_array_equal(stale[0, 0, 0], data.impulse[index * 128])
            if level == 'level1':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                outputs = _compiled(kernel, args, tmp_path / f'{frame}-{index}')
            for field, output in zip(kernel.writes, outputs, strict=True):
                assert output.shape == (128, 1, 1, nv if field == 'qvel' else 4 + neq)
                assert output.dtype == (np.int32 if field == 'active' else np.float32)
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        actual = tuple(np.concatenate(parts)[:nenv, 0, 0] for parts in zip(*batches, strict=True))
        _check(data, steps, actual)
        if previous is not None:
            assert not np.array_equal(actual[0], previous[0])
            if steps:
                assert not np.array_equal(actual[1], previous[1])
        previous = actual
