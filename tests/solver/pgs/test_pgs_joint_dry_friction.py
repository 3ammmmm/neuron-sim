"""Analytic rows and independent dense constraint-space sweeps.

Check the same dry-friction frames in NKI and trn2 instruction simulation.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_joint_dry_friction.reference import FrictionResult, run
from tests.constraint.core.test_efc_jac import compile_program

CASES = [
    ('capture', 1, 1, 1), ('capture', 1, 2, 1), ('breakaway', 1, 2, 1),
    ('warm', 7, 0, 1), ('warm', 7, 3, 1), ('inactive', 7, 0, 1), ('inactive', 7, 2, 1),
    ('budget', 129, 1, 1),
    ('dense', 7, 1, 1), ('dense', 129, 2, 1), ('dense', 129, 6, 2), ('empty', 7, 2, 1),
]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('speed, seed, step, loss, expected, sticking', [
    (6, 0, .25, 4, -1, False),
    (-6, 0, .25, 4, 1, False),
    (1, 0, .25, 4, -.5, True),
    (-2, 0, .25, 4, 1, True),
    (0, .75, .25, 4, .75, True),
    (6, .75, .25, 4, -1, False),
    (0, -2, .125, 4, -.5, False),
    (2, 1, 0, 4, 0, False),
    (-1, -.5, .25, 0, 0, False),
])
def test_single_row(dtype, speed, seed, step, loss, expected, sticking):
    result = run(np.array([[speed, 3]], dtype), np.array([[[1, 0]]], dtype),
                 np.array([[[2, -1]]], dtype), np.array([[loss]], dtype), step,
                 np.array([[True]]), np.array([[seed]], dtype), 3)
    change = expected - seed
    np.testing.assert_array_equal(result.impulse, [[expected]])
    np.testing.assert_array_equal(result.history, [[[expected]] * 3])
    np.testing.assert_array_equal(result.qvel, [[speed + 2 * change, 3 - change]])
    np.testing.assert_array_equal(result.efc_vel, [[speed + 2 * change]])
    np.testing.assert_array_equal(result.active, [[step * loss > 0]])
    np.testing.assert_array_equal(result.sticking, [[sticking]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('iterations', [1, 2])
def test_capture_after_slip(dtype, iterations):
    result = run(np.array([[1.25, 2.5]], dtype), np.eye(2, dtype=dtype)[None],
                 np.array([[[1, .5], [.5, 1]]], dtype), np.array([[1, 4]], dtype),
                 1, np.ones((1, 2), bool), iterations=iterations)
    exits = [[-1, -2], [-.25, -2.375]]
    np.testing.assert_array_equal(result.history, [exits[:iterations]])
    np.testing.assert_array_equal(result.sticking, [[iterations == 2, True]])
    np.testing.assert_array_equal(result.efc_vel, [[-.75 if iterations == 1 else -.1875, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_breakaway_after_capture(dtype):
    inputs = (np.array([[.75, -2.125]], dtype), np.eye(2, dtype=dtype)[None],
              np.array([[[1, .5], [.5, 1]]], dtype), np.array([[1, 4]], dtype),
              1, np.ones((1, 2), bool))
    first = run(*inputs)
    second = run(*inputs, iterations=2)
    np.testing.assert_array_equal(first.sticking, [[True, True]])
    np.testing.assert_array_equal(second.sticking, [[False, True]])
    np.testing.assert_array_equal(second.history, [[[-.75, 2.5], [-1, 2.625]]])
    np.testing.assert_array_equal(second.efc_vel, [[1.0625, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_response_and_padding(dtype):
    jac = np.array([[[1, 0], [np.nan, np.nan], [0, 1]]], dtype)
    response = np.array([[[0, 0], [np.nan, np.nan], [0, 2]]], dtype)
    with np.errstate(all='raise'):
        result = run(np.array([[3, -4]], dtype), jac, response, np.array([[2, np.nan, 5]], dtype),
                     1, np.array([[True, False, True]]), np.array([[5, np.nan, 0]], dtype), 2)
    np.testing.assert_array_equal(result.qvel, [[3, 0]])
    np.testing.assert_array_equal(result.efc_vel, [[3, 0, 0]])
    np.testing.assert_array_equal(result.history, [[[0, 0, 2], [0, 0, 2]]])
    np.testing.assert_array_equal(result.active, [[False, False, True]])
    np.testing.assert_array_equal(result.sticking, result.active)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_rows(dtype):
    velocity = np.ones((7, 3), dtype)
    rows = np.empty((7, 0, 3), dtype)
    result = run(velocity, rows, rows, np.empty((7, 0), dtype), .1, np.empty((7, 0), bool), iterations=4)
    np.testing.assert_array_equal(result.qvel, velocity)
    assert result.history.shape == (7, 4, 0)
    assert result.efc_vel.shape == (7, 0)


def _dense(qvel, jac, response, loss, step, valid, seed, iterations):
    velocity = qvel.astype(np.float64)
    total = np.where(valid, seed, 0).astype(np.float64)
    speeds = np.zeros_like(total)
    history = np.zeros((len(qvel), iterations, valid.shape[1]))
    sticking = np.zeros_like(valid)
    for env, mask in enumerate(valid):
        rows = np.flatnonzero(mask)
        basis = jac[env, rows].astype(np.float64)
        columns = response[env, rows].T.astype(np.float64)
        matrix = basis @ columns
        initial = total[env, rows]
        bias = basis @ velocity[env] - matrix @ initial
        values = initial.copy()
        for sweep in range(iterations):
            for index, row in enumerate(rows):
                bound = float(step[env]) * float(loss[env, row])
                values[index] = 0
                free = -(bias[index] + matrix[index] @ values) / matrix[index, index]
                values[index] = min(bound, max(-bound, free))
                sticking[env, row] = abs(free) <= bound
            history[env, sweep, rows] = values
        total[env, rows] = values
        velocity[env] += columns @ (values - initial)
        speeds[env, rows] = bias + matrix @ values
    return velocity, total, speeds, valid, sticking, history


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 6])
def test_dense_sweeps(dtype, nenv, iterations):
    rng = np.random.default_rng(58)
    jac = np.tile(np.array([[1, 1, 0], [0, 1, 1]], dtype), (nenv, 1, 1))
    response = jac * np.array([.75, .25, .75], dtype)
    qvel = rng.integers(-2048, 2049, (nenv, 3)).astype(dtype) / 1024
    seed = rng.integers(-1024, 1025, (nenv, 2)).astype(dtype) / 1024
    loss = rng.integers(64, 1025, (nenv, 2)).astype(dtype) / 256
    step = rng.integers(1, 129, nenv).astype(dtype) / 256
    valid = np.ones((nenv, 2), bool)
    valid[1::4, 0] = False
    valid[3::7] = False
    inputs = qvel, jac, response, loss, step, valid, seed
    expected = _dense(*inputs, iterations)
    for array in inputs:
        array.flags.writeable = False
    with np.errstate(all='raise'):
        result = run(*inputs, iterations)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.shape == reference.shape
        if reference.dtype == bool:
            np.testing.assert_array_equal(actual, reference, strict=True)
            continue
        assert actual.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, reference)
        else:
            bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
            ratio = np.max(np.abs(actual - reference) / bound, initial=0)
            assert ratio <= 1
    if iterations:
        assert np.all(np.abs(result.history) <= (step[:, None] * loss)[:, None])


def _frame(case, nenv):
    rng = np.random.default_rng(158)
    jac = np.tile(np.array([[1, 1, 0], [0, 1, 1]], np.float32), (nenv, 1, 1))
    response = jac * np.array([.75, .5, 1.25], np.float32)
    qvel = rng.uniform(-2, 2, (nenv, 3)).astype(np.float32)
    loss = rng.uniform(.1, 4, (nenv, 2)).astype(np.float32)
    dt = rng.uniform(.01, .5, nenv).astype(np.float32)
    seed = rng.uniform(-1, 1, (nenv, 2)).astype(np.float32)
    valid = np.ones((nenv, 2), bool)
    if case in ('capture', 'breakaway'):
        jac = np.eye(2, dtype=np.float32)[None]
        response = np.array([[[1, .5], [.5, 1]]], np.float32)
        qvel = np.array([[1.25, 2.5] if case == 'capture' else [.75, -2.125]], np.float32)
        loss[:] = [1, 4]
        dt[:] = 1
        seed[:] = 0
    elif case == 'budget':
        jac[:] = [[1, 0, 0], [0, 1, 0]]
        response[:] = [[1, .5, 0], [.5, 1, 0]]
        qvel[:] = [1.25, 2.5, -1]
        seed[:] = [.25, -.5]
        loss[:] = [1, 4]
        dt[:] = 1
        dt[1::2] = .5
        loss[2::4, 0] = .25
        loss[-1, 1] = 0
    elif case == 'warm':
        jac = np.tile(np.array([[[1, 0]]], np.float32), (nenv, 1, 1))
        response = np.tile(np.array([[[2, -1]]], np.float32), (nenv, 1, 1))
        qvel = np.column_stack(([6, -6, -2, 0, 2, -1, 0], np.full(nenv, 3))).astype(np.float32)
        seed = np.array([.75, 0, 0, -2, 1, -.5, .75], np.float32)[:, None]
        dt[:] = [.25, .25, .25, .125, 0, .25, .25]
        loss = np.full((nenv, 1), 4, np.float32)
        loss[5] = 0
        valid = valid[:, :1]
    elif case == 'inactive':
        response[:, 0] = 0
        response[1::2, 0] = [-1, 0, 0]
        valid[:, 1] = False
        jac[:, 1] = response[:, 1] = np.nan
        seed[:, 1] = loss[:, 1] = np.nan
    elif case == 'empty':
        jac, response, loss, valid, seed = (value[:, :0] for value in (jac, response, loss, valid, seed))
    else:
        valid[1::4, 0] = False
        valid[3::7] = False
        response[2::5, 1] = 0
        dt[::9] = 0
        loss[::11, 1] = 0
    return SimpleNamespace(nenv=nenv, qvel=qvel, efc_J=jac, response=response, efc_frictionloss=loss,
                           dt=dt, valid=valid, impulse=seed)


def _check(case, actual, expected, data, steps):
    for name, result, target in zip(FrictionResult._fields, actual, expected, strict=True):
        if target.dtype == bool or case != 'dense' or not steps:
            np.testing.assert_array_equal(result, target, err_msg=name)
            continue
        reference = target.astype(np.float64)
        ratio = abs(result - reference) / ((abs(reference) + 1) * (16 * np.finfo(np.float32).eps))
        assert ratio.max() <= 1, name
    dead = ~data.valid | (np.sum(data.efc_J * data.response, axis=-1) <= 0)
    np.testing.assert_array_equal(actual.impulse[dead], 0)
    np.testing.assert_array_equal(actual.history.transpose(0, 2, 1)[dead], 0)
    np.testing.assert_array_equal(actual.qvel[dead.all(axis=1)], data.qvel[dead.all(axis=1)])
    np.testing.assert_array_equal(actual.efc_vel[~data.valid], 0)
    if steps:
        bound = data.dt[:, None] * data.efc_frictionloss
        clipped = abs(expected.history) == bound[:, None]
        np.testing.assert_array_equal(actual.history[clipped], expected.history[clipped])
        np.testing.assert_array_equal(actual.history[:, -1], actual.impulse)
    if case == 'capture':
        np.testing.assert_array_equal(actual.history, [[[-1, -2], [-.25, -2.375]][:steps]])
        np.testing.assert_array_equal(actual.sticking, [[steps == 2, True]])
    if case == 'breakaway':
        np.testing.assert_array_equal(actual.history, [[[-.75, 2.5], [-1, 2.625]]])
        np.testing.assert_array_equal(actual.sticking, [[False, True]])
    if case == 'budget':
        np.testing.assert_array_equal(actual.impulse[[0, 1, 2, -1]],
                                      [[-1, -2.375], [-.5, -2], [-.25, -2.75], [-1, 0]])


def _exercise(case, nenv, steps, group, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_joint_dry_friction import kernel as pgs_joint_dry_friction

    data = _frame(case, nenv)
    rows, nv = data.efc_J.shape[1:]
    kernel = pgs_joint_dry_friction.build(G=group, rows=rows, nv=nv, iterations=steps)
    assert kernel.writes == FrictionResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    expected = run(*(getattr(data, name) for name in kernel.reads), iterations=steps)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if folder is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            path = folder / str(index)
            path.mkdir()
            outputs, seconds, counts = compile_program(kernel, args, path)
            assert counts
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        physical = dict(zip(kernel.output_names, outputs, strict=True))
        for name, value in physical.items():
            target = getattr(expected, name)
            assert value.dtype == (np.int32 if target.dtype == bool else np.float32)
            tail = target.shape[1:] if target.ndim == 3 else (1, target.shape[1])
            assert value.shape == (128, group, *tail)
        batches.append(physical)
    assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
    fields = []
    for name, target in expected._asdict().items():
        if not target.size:
            assert name not in batches[0]
            fields.append(np.empty_like(target))
        else:
            fields.append(np.concatenate([batch[name] for batch in batches]).reshape(-1, *target.shape[1:])[:nenv])
    _check(case, FrictionResult(*fields), expected, data, steps)


@pytest.mark.simulator
@pytest.mark.parametrize('case, nenv, steps, group', CASES)
def test_nki(case, nenv, steps, group):
    _exercise(case, nenv, steps, group)


@pytest.mark.compiled
@pytest.mark.parametrize('case, nenv, steps, group', CASES)
def test_trn2(tmp_path, case, nenv, steps, group):
    _exercise(case, nenv, steps, group, tmp_path)
