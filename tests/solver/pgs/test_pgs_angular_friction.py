"""Closed-form torque balances and an independent contact-space recurrence, then the kernel against the reference.

The kernel cases exercise the same physical batches in NKI and in compiled trn2 simulation.
"""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.pgs.pgs_angular_friction.reference import pgs_angular_friction
from neuron_sim.solver.pgs.pgs_angular_friction.reference import pgs_angular_friction as numpy_ref


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference(cvel, inv_inertia, body_id, frame, normal_impulse, friction, old_impulse, valid, iterations):
    velocity = cvel.astype(np.float64)
    impulse = np.zeros_like(old_impulse, dtype=np.float64)
    change = np.zeros_like(impulse)
    width = 3 * cvel.shape[1]
    for env, mask in enumerate(valid):
        slots = np.flatnonzero(mask)
        mobility = np.zeros((width, width))
        for body, tensor in enumerate(inv_inertia[env]):
            block = slice(3 * body, 3 * body + 3)
            mobility[block, block] = tensor
        jac = np.zeros((3 * len(slots), width))
        for index, slot in enumerate(slots):
            rows = slice(3 * index, 3 * index + 3)
            left, right = body_id[env, slot]
            jac[rows, 3 * left:3 * left + 3] = -frame[env, slot]
            jac[rows, 3 * right:3 * right + 3] = frame[env, slot]
        matrix = jac @ mobility @ jac.T
        angular = velocity[env, :, :3].flatten()
        speed = jac @ angular
        bounds = (normal_impulse[env, slots, None].astype(np.float64) * friction[env, slots]).flatten()
        seed = old_impulse[env, slots].astype(np.float64).flatten()
        seed[matrix.diagonal() == 0] = 0
        values = seed.copy()
        for _ in range(iterations):
            for row, mass in enumerate(matrix.diagonal()):
                if mass > 0:
                    residual = speed[row] + matrix[row] @ (values - seed)
                    values[row] = max(-bounds[row], min(bounds[row], values[row] - residual / mass))
        impulse[env, slots] = values.reshape(-1, 3)
        change[env, slots] = (values - seed).reshape(-1, 3)
        velocity[env, :, :3] = (angular + mobility @ jac.T @ (values - seed)).reshape(-1, 3)
    return impulse, change, velocity


def _check(inputs, iterations):
    original = [array.copy() for array in inputs]
    expected = _reference(*inputs, iterations)
    with np.errstate(all='raise'):
        result = pgs_angular_friction(*inputs, iterations)
    for array, before in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(array, before)
    for actual, target in zip(result[:2], expected[:2], strict=True):
        testing.assert_fields({'efc_force': actual}, {'efc_force': target}, 'solve_cg@training', dtype=inputs[0].dtype)
        np.testing.assert_array_equal(actual[~inputs[-1]], 0)
    testing.assert_fields({'cvel': result[2]}, {'cvel': expected[2]}, 'com_vel', dtype=inputs[0].dtype)
    np.testing.assert_array_equal(result[2][..., 3:], inputs[0][..., 3:])
    if iterations:
        valid = inputs[-1]
        assert np.all(abs(result[0][valid]) <= inputs[4][valid, None] * inputs[5][valid])
    return result


def _reference_pair(dtype):
    cvel = np.array([[[0, 0, 0, 7, 8, 9], [8, -4, 12, -1, 2, 3]]], dtype)
    inertia = np.array([[np.diag([1, 2, 3]), np.diag([3, 2, 1])]], dtype)
    frame = np.eye(3, dtype=dtype)[[2, 0, 1]][None, None]
    return (cvel, inertia, np.array([[[0, 1]]]), frame, np.array([[2]], dtype),
            np.array([[[2, 2, 2]]], dtype), np.zeros((1, 1, 3), dtype), np.array([[True]]))


@pytest.mark.parametrize('coefficients, expected', [
    ([2, 2, 2], [-3, -2, 1]),
    ([1, .25, .125], [-2, -.5, .25]),
    ([0, 1, .5], [0, -2, 1]),
    ([1.5, 0, 0], [-3, 0, 0]),
    ([0, 0, 0], [0, 0, 0]),
])
def test_diagonal_axes(dtype, coefficients, expected):
    inputs = _reference_pair(dtype)
    inputs[5][:] = coefficients
    impulse, change, velocity = _check(inputs, 3)
    np.testing.assert_array_equal(impulse, [[expected]])
    np.testing.assert_array_equal(change, impulse)
    torque = np.array(expected)[[1, 2, 0]]
    np.testing.assert_array_equal(velocity[0, 0, :3], -torque * [1, 2, 3])
    np.testing.assert_array_equal(velocity[0, 1, :3], [8, -4, 12] + torque * [3, 2, 1])


@pytest.mark.parametrize('load, iterations, expected', [
    (0, 0, [3, -2, 1]), (0, 1, [0, 0, 0]), (.25, 4, [.5, -.5, .5]), (2, 3, [3, -2, 1]),
])
def test_history_at_rest(dtype, load, iterations, expected):
    inputs = _reference_pair(dtype)
    inputs[0][..., :3] = 0
    inputs[4][:] = load
    inputs[6][:] = [3, -2, 1]
    impulse, change, velocity = _check(inputs, iterations)
    np.testing.assert_array_equal(impulse, [[expected]])
    np.testing.assert_array_equal(change, impulse - inputs[6])
    if not load and iterations:
        np.testing.assert_array_equal(velocity[0, :, :3], [[-2, 2, 9], [6, -2, -3]])


@pytest.mark.parametrize('fixed', [(0,), (1,), (0, 1)])
def test_static_endpoints(dtype, fixed):
    inputs = _reference_pair(dtype)
    inputs[1][0, fixed] = 0
    inputs[0][0, fixed, :3] = 0
    inputs[6][:] = [1, -1, 1]
    impulse, change, velocity = _check(inputs, 2)
    np.testing.assert_array_equal(velocity[0, fixed], inputs[0][0, fixed])
    if len(fixed) == 2:
        np.testing.assert_array_equal(impulse, 0)
        np.testing.assert_array_equal(change, 0)


@pytest.mark.parametrize('iterations, expected', [(1, [2, 1, 1]), (2, [1.5, 1.25, 1.25])])
def test_reference_shared_body(dtype, iterations, expected):
    velocity = np.zeros((1, 3, 6), dtype)
    velocity[0, 0, 0] = 4
    inputs = (velocity, np.tile(np.eye(3, dtype=dtype), (1, 3, 1, 1)), np.array([[[0, 1], [1, 2]]]),
              np.tile(np.eye(3, dtype=dtype), (1, 2, 1, 1)), np.full((1, 2), 4, dtype),
              np.ones((1, 2, 3), dtype), np.zeros((1, 2, 3), dtype), np.ones((1, 2), bool))
    _, _, updated = _check(inputs, iterations)
    np.testing.assert_array_equal(updated[0, :, 0], expected)


@pytest.mark.parametrize('nenv, slots', [(1, 0), (1, 4), (7, 4), (129, 4)])
@pytest.mark.parametrize('iterations', [1, 5])
def test_rotated_batch(dtype, nenv, slots, iterations):
    rng = np.random.default_rng(28)
    velocity = rng.normal(size=(nenv, 4, 6)).astype(dtype)
    basis = rng.normal(size=(nenv, 4, 3, 3))
    inertia = (basis @ basis.swapaxes(-1, -2) + np.eye(3)).astype(dtype)
    inertia[:, 0] = 0
    velocity[:, 0] = 0
    pairs = np.tile([[0, 1], [1, 2], [3, 1], [2, 3]], (nenv, 1, 1))[:, :slots]
    frame = np.linalg.qr(rng.normal(size=(nenv, slots, 3, 3)))[0].astype(dtype)
    load = rng.uniform(0, 3, (nenv, slots)).astype(dtype)
    friction = rng.uniform(0, 1, (nenv, slots, 3)).astype(dtype)
    history = rng.uniform(-.5, .5, friction.shape).astype(dtype)
    valid = np.ones(load.shape, bool)
    if nenv > 1:
        valid[1] = False
        valid[2::3, 1] = False
        pairs[::2] = pairs[::2, ::-1].copy()
    pairs[~valid] = 99
    for array in (frame, load, friction, history):
        array[~valid] = np.nan
    inputs = (velocity, inertia, pairs, frame, load, friction, history, valid)
    result = _check(inputs, iterations)
    if nenv > 1:
        np.testing.assert_array_equal(result[2][1], velocity[1])
        last = pgs_angular_friction(*(array[-1:] for array in inputs), iterations)
        for batch, single in zip(result, last, strict=True):
            np.testing.assert_array_equal(batch[-1:], single)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def compiler(request, monkeypatch):
    if request.param == 'level1':
        return None
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    return compiled.fresh()


def _compare(name, actual, expected):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(actual), classify(expected))
    finite = np.isfinite(expected)
    if finite.any():
        reference = expected[finite].astype(np.float64)
        errors = np.zeros(expected.shape, np.float64)
        errors[finite] = abs(actual[finite] - reference) / (abs(reference) + 1)
        assert errors.max() <= 16 * np.finfo(np.float32).eps


def _run(compiler, folder, inputs, iterations, group=1, reference=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_angular_friction import kernel as pgs_angular_friction

    cvel, inertia, _, _, _, _, history, valid = inputs
    expected = numpy_ref(*(inputs if reference is None else reference), iterations)
    data = SimpleNamespace(nenv=len(cvel), **dict(zip(pgs_angular_friction.BINDING.reads, inputs, strict=True)))
    batches = []
    with _testing.simulator_only() if compiler is None else nullcontext():
        kernel = pgs_angular_friction.build(G=group, nbody=cvel.shape[1], slots=valid.shape[1], iterations=iterations)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        for index, args in enumerate(kernel.batches(data)):
            if compiler is None:
                result = kernel.simulate_batch(*args)
            else:
                artifacts = folder / str(index)
                artifacts.mkdir(parents=True)
                neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                     simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                if valid.shape[1]:
                    assert compiler.instruction_counts(artifacts)['TENSOR_TENSOR'] > 0
            batches.append(result if isinstance(result, tuple) else (result,))
    assert len(batches) == (len(cvel) + 128 * group - 1) // (128 * group)
    fields = [np.concatenate(parts, axis=0) for parts in zip(*batches, strict=True)]
    if not valid.shape[1]:
        fields = [np.empty_like(history), np.empty_like(history), *fields]
    outputs = tuple(field.reshape(-1, *target.shape[1:])[:len(cvel)] if target.size else field
                    for field, target in zip(fields, expected, strict=True))
    for name, actual, target in zip(kernel.writes, outputs, expected, strict=True):
        _compare(name, actual, target)
    impulse, change, velocity = outputs
    np.testing.assert_array_equal(velocity[..., 3:], cvel[..., 3:])
    fixed = (inertia == 0).all(axis=(-1, -2))
    np.testing.assert_array_equal(velocity[fixed], cvel[fixed])
    np.testing.assert_array_equal(velocity[~valid.any(axis=1)], cvel[~valid.any(axis=1)])
    for field in (impulse, change):
        np.testing.assert_array_equal(field[~valid], 0.)
    if iterations:
        assert (abs(impulse[valid]) <= inputs[4][valid, None] * inputs[5][valid]).all()
    return outputs, expected


def _kernel_pair():
    return (np.array([[[0, 0, 0, 1, 2, 3], [8, -4, 12, 4, 5, 6]]], np.float32),
            np.array([[np.diag([1, 2, 3]), np.diag([3, 2, 1])]], np.float32), np.array([[[0, 1]]], np.int32),
            np.eye(3, dtype=np.float32)[[2, 0, 1]][None, None], np.array([[2]], np.float32),
            np.full((1, 1, 3), 2, np.float32), np.zeros((1, 1, 3), np.float32), np.ones((1, 1), bool))


@pytest.mark.simulator
@pytest.mark.parametrize('coefficients, solution', [
    ((2, 2, 2), (-3, -2, 1)), ((1, .25, .125), (-2, -.5, .25)), ((0, 1, 0), (0, -2, 0)),
])
def test_independent_bounds(compiler, tmp_path, coefficients, solution):
    inputs = _kernel_pair()
    inputs[5][:] = coefficients
    (impulse, change, velocity), _ = _run(compiler, tmp_path, inputs, 1)
    np.testing.assert_array_equal(impulse, [[solution]])
    np.testing.assert_array_equal(change, impulse)
    torque = np.array(solution)[[1, 2, 0]]
    np.testing.assert_array_equal(velocity[0, 0, :3], -torque * [1, 2, 3])
    np.testing.assert_array_equal(velocity[0, 1, :3], [8, -4, 12] + torque * [3, 2, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('iterations, load, solution', [
    (0, 0, (3, -2, 1)), (1, 0, (0, 0, 0)), (2, .25, (.5, -.5, .5)), (1, 2, (3, -2, 1)),
])
def test_warm_start(compiler, tmp_path, iterations, load, solution):
    inputs = _kernel_pair()
    inputs[0][..., :3] = 0
    inputs[4][:] = load
    inputs[6][:] = [3, -2, 1]
    (impulse, change, _), _ = _run(compiler, tmp_path, inputs, iterations)
    np.testing.assert_array_equal(impulse, [[solution]])
    np.testing.assert_array_equal(change, impulse - inputs[6])


@pytest.mark.simulator
@pytest.mark.parametrize('blocked', ['both', 'one_axis', 'second'])
def test_no_response(compiler, tmp_path, blocked):
    inputs = _kernel_pair()
    inputs[6][:] = [2, -1, 1]
    if blocked == 'both':
        inputs[1][:] = 0
    elif blocked == 'one_axis':
        inputs[1][..., 2, 2] = 0
    else:
        inputs[1][:, 1] = 0
    (impulse, change, velocity), _ = _run(compiler, tmp_path, inputs, 1)
    if blocked != 'second':
        for field in (impulse, change):
            np.testing.assert_array_equal(field[..., :3 if blocked == 'both' else 1], 0.)
        np.testing.assert_array_equal(velocity[..., 2], inputs[0][..., 2])


@pytest.mark.simulator
@pytest.mark.parametrize('iterations, solution', [(1, [2, 1, 1]), (2, [1.5, 1.25, 1.25])])
def test_kernel_shared_body(compiler, tmp_path, iterations, solution):
    cvel = np.zeros((1, 3, 6), np.float32)
    cvel[0, 0, 0] = 4
    identity = np.eye(3, dtype=np.float32)
    inputs = (cvel, np.tile(identity, (1, 3, 1, 1)), np.array([[[0, 1], [1, 2]]], np.int32),
              np.tile(identity, (1, 2, 1, 1)), np.full((1, 2), 4, np.float32), np.ones((1, 2, 3), np.float32),
              np.zeros((1, 2, 3), np.float32), np.ones((1, 2), bool))
    (_, _, velocity), _ = _run(compiler, tmp_path, inputs, iterations)
    np.testing.assert_array_equal(velocity[0, :, 0], solution)


def _rotated(nenv, slots):
    rng = np.random.default_rng(128)
    cvel = rng.normal(size=(nenv, 4, 6)).astype(np.float32)
    basis = rng.normal(size=(nenv, 4, 3, 3))
    inertia = (basis @ basis.swapaxes(-1, -2) + np.eye(3)).astype(np.float32)
    inertia[:, 0] = 0
    pairs = np.tile(np.array([[0, 1], [1, 2], [3, 1], [2, 3]], np.int32), (nenv, 1, 1))[:, :slots]
    pairs[::2] = pairs[::2, ::-1].copy()
    frame = np.linalg.qr(rng.normal(size=(nenv, slots, 3, 3)))[0].astype(np.float32)
    load = rng.uniform(0, 3, (nenv, slots)).astype(np.float32)
    friction = rng.random((nenv, slots, 3), dtype=np.float32)
    history = rng.uniform(-.5, .5, friction.shape).astype(np.float32)
    valid = np.ones(load.shape, bool)
    valid[1::5] = False
    valid[2::3, 1:2] = False
    pairs[~valid] = [-1, 999]
    frame[~valid] = history[~valid] = np.nan
    load[~valid] = friction[~valid] = np.inf
    cvel[1, 1, 3:] = [np.nan, np.inf, -np.inf]
    return cvel, inertia, pairs, frame, load, friction, history, valid


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, slots, group, iterations', [(7, 0, 1, 1), (7, 4, 1, 3), (129, 4, 1, 2), (129, 2, 2, 1)])
def test_rotated_batches(compiler, tmp_path, nenv, slots, group, iterations):
    _run(compiler, tmp_path, _rotated(nenv, slots), iterations, group)


@pytest.mark.simulator
def test_frame_change(compiler, tmp_path):
    inputs = _rotated(7, 3)
    actual, expected = _run(compiler, tmp_path / 'first', inputs, 2)
    inputs[3][:] = inputs[3][:, :, [1, 2, 0]]
    inputs[4][:, 0] = 0

    def advance(previous):
        return previous[2], *inputs[1:6], previous[0], inputs[7]

    _run(compiler, tmp_path / 'next', advance(actual), 2, reference=advance(expected))
