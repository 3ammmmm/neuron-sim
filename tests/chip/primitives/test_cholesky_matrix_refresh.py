"""Exercise numeric factor refresh on one resident Cholesky workspace per case."""

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from tests.chip.primitives.test_chol import _digest, _workspace
from tests.primitives.test_cholesky_active_block import _systems
from tests.primitives.test_cholesky_numeric_refresh import _check_numeric
from tests.primitives.test_chol import RESIDUAL_ENTRY, _residual_tolerance, check_residual
from tests.support import machine

pytestmark = pytest.mark.chip

CASES = [(7, 6, 1), (7, 27, 3), (128, 6, 3), (128, 27, 1), (129, 6, 1), (129, 27, 3)]


@pytest.fixture(scope='module')
def records():
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    cases = []
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', scope='standalone Cholesky', cases=cases,
                  versions={key: image['versions'][key] for key in ('nki', 'neuronx-cc', 'nrtpy', 'numpy')},
                  kernel_sha256=sha256(Path(_chol.__file__).read_bytes()).hexdigest())
    yield cases
    if (destination := os.getenv('CHOLESKY_MATRIX_REFRESH_REPORT')) and len(cases) == len(CASES):
        Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _switch(matrix, selected):
    signs = np.ones(selected.shape, dtype=np.float32)
    changed = np.flatnonzero(selected.sum(axis=1) >= 2)
    signs[changed, selected[changed].argmax(axis=1)] = -1
    flip = (signs[:, :, None] != signs[:, None, :]) & (matrix != 0)
    other = np.where(flip, -matrix, matrix)
    np.testing.assert_array_equal(other.diagonal(axis1=1, axis2=2), matrix.diagonal(axis1=1, axis2=2))
    np.testing.assert_array_equal(np.flatnonzero(np.any(other != matrix, axis=(1, 2))), changed)
    assert not np.any(flip & ~(selected[:, :, None] & selected[:, None, :]))
    return other


def _reconstruction(matrix, lower):
    factor = lower.astype(np.float64)
    identity = np.broadcast_to(np.eye(matrix.shape[-1]), matrix.shape)
    return check_residual(matrix, identity, factor @ factor.swapaxes(1, 2), 'kernel')


def _validate(matrix, rhs, active, result):
    lower, failed, solution = result
    assert failed.dtype == np.int32 and not failed.any()
    assert solution.dtype == np.float32 and np.isfinite(solution).all()
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    assert np.all(lower.diagonal(axis1=1, axis2=2) > 0)
    factor_ratio = _check_numeric('lower', lower, np.linalg.cholesky(matrix.astype(np.float64)))
    full_solution = check_residual(matrix, solution, rhs, 'kernel')
    full_factor = _reconstruction(matrix, lower)
    peak = np.zeros(5)
    orders = active.sum(axis=1)
    bound = 16 * float(np.finfo(np.float32).eps)
    for order in np.unique(orders[orders > 0]):
        env = np.flatnonzero(orders == order)
        rows = np.nonzero(active[env])[1].reshape(len(env), order)
        square = env[:, None, None], rows[:, :, None], rows[:, None, :]
        block = matrix[square].astype(np.float64)
        force = rhs[env[:, None], rows].astype(np.float64)
        actual = solution[env[:, None], rows].astype(np.float64)
        tolerance = _residual_tolerance(order, RESIDUAL_ENTRY['kernel'])
        backward = check_residual(block, actual, force, 'kernel') / tolerance
        reconstruction = _reconstruction(block, lower[square]) / tolerance
        expected = np.linalg.solve(block, force)
        condition = np.linalg.cond(block, np.inf)
        forward = np.abs(actual - expected) / (bound * condition[:, None, None] * (1 + np.abs(expected)))
        residual = np.abs(block @ actual - force) / (bound * (np.abs(block) @ np.abs(actual) + np.abs(force) + 1))
        assert forward.max() <= 1 and residual.max() <= 1
        peak = np.maximum(peak, [condition.max(), forward.max(), residual.max(), backward, reconstruction])
    return dict(factor_ratio=factor_ratio, full_solution_error=full_solution, full_factor_error=full_factor,
                max_condition=peak[0], forward_ratio=peak[1], residual_ratio=peak[2],
                active_solution_ratio=peak[3], active_reconstruction_ratio=peak[4])


def _reject_wrong_system(matrix, rhs, lower, solution):
    with pytest.raises(AssertionError):
        check_residual(matrix, solution, rhs, 'kernel')
    with pytest.raises(AssertionError):
        _reconstruction(matrix, lower)


@pytest.mark.parametrize('nenv,size,nrhs', CASES)
def test_matrix_refresh(nenv, size, nrhs, tmp_path, records):
    from neuron_sim.primitives.chol import kernel as _chol

    _, active, first, rhs = next(_systems(nenv, size, nrhs))
    orders = active.sum(axis=1)
    changed = (orders >= 2) & (np.arange(nenv) % 5 != 0)
    changed[-1] = True
    assert len(np.unique(orders[changed])) >= 2 and np.any(~changed & (orders >= 2))
    second = _switch(first, active & changed[:, None])
    inactive = _switch(first, ~active)
    case = dict(nenv=nenv, nv=size, nrhs=nrhs, seed=1212 + nenv + size + nrhs, orders=orders.tolist(),
                active_bits=(active @ (1 << np.arange(size))).tolist(), changed_env=np.flatnonzero(changed).tolist(),
                mask_sha256=_digest(active), launches=[])
    kernel = _chol.build(nv=size, nrhs=nrhs, G=(nenv + 127) // 128)
    launch = _workspace(kernel, tmp_path, case)
    square = active[:, :, None] & active[:, None, :]
    rhs_id = _digest(rhs)
    for name, matrix in [('A', first), ('B', second), ('A_restore', first), ('inactive_only', inactive)]:
        result, run = launch(matrix, rhs, False)
        lower, failed, solution = result
        assert _digest(rhs) == rhs_id
        run.update(name=name, matrix_sha256=_digest(matrix), rhs_sha256=rhs_id, lower_sha256=_digest(lower),
                   solution_sha256=_digest(solution), failed_count=int(failed.sum()))
        run.update(_validate(matrix, rhs, active, result))
        case['launches'].append(run)
        if name == 'A':
            baseline = result
        elif name == 'B':
            for current, previous in zip(result, baseline, strict=True):
                assert current[~changed].tobytes() == previous[~changed].tobytes()
            np.testing.assert_array_equal(np.any(square & (lower != baseline[0]), axis=(1, 2)), changed)
            np.testing.assert_array_equal(np.any(active[:, :, None] & (solution != baseline[2]), axis=(1, 2)), changed)
            _reject_wrong_system(second, rhs, baseline[0], baseline[2])
            diagonal = second.diagonal(axis1=1, axis2=2)
            _reject_wrong_system(second, rhs, np.eye(size) * np.sqrt(diagonal[:, :, None]), rhs / diagonal[:, :, None])
        elif name == 'A_restore':
            for current, previous in zip(result, baseline, strict=True):
                assert current.tobytes() == previous.tobytes()
        else:
            assert lower[square].tobytes() == baseline[0][square].tobytes()
            assert solution[active].tobytes() == baseline[2][active].tobytes()
            assert np.any(solution[~active] != baseline[2][~active])
    records.append(case)
