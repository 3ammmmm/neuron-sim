"""Hand solutions and independent incremental velocity checks for contact PGS, then the kernel against the reference.

The kernel cases are shared float32 witnesses for both execution levels.
The compiled cases run every physical batch through the trn2 compiler simulator.
"""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.pgs.pgs_contact_sweep.reference import pgs_contact_sweep
from neuron_sim.solver.pgs.pgs_contact_sweep.reference import pgs_contact_sweep as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference(matrix, bias, friction, impulse, valid, iterations):
    nenv, ncontact = valid.shape
    force = np.zeros(impulse.shape)
    velocity = np.zeros_like(force)
    live = np.zeros_like(valid)
    exits = np.zeros((nenv, iterations, ncontact, 3))
    for env in range(nenv):
        response = matrix[env].astype(np.float64)
        values = force[env].ravel()
        speeds = velocity[env].ravel()
        for block in range(ncontact):
            start = 3 * block
            if valid[env, block] and all(response[row, row] > 0 for row in range(start, start + 3)):
                live[env, block] = True
                force[env, block] = impulse[env, block]
        rows = [row for row in range(3 * ncontact) if live[env, row // 3]]
        for row in rows:
            speeds[row] = float(bias[env].flat[row]) + sum(response[row, col] * values[col] for col in rows)
        for sweep in range(iterations):
            for block in np.flatnonzero(live[env]):
                normal = 3 * block
                first, second = normal + 1, normal + 2
                updated = max(0., values[normal] - speeds[normal] / response[normal, normal])
                for row in rows:
                    speeds[row] += response[row, normal] * (updated - values[normal])
                values[normal] = updated
                left = values[first] - speeds[first] / response[first, first]
                right = values[second] - speeds[second] / response[second, second]
                radius = updated * float(friction[env, block])
                length = math.hypot(left, right)
                if length > radius:
                    left, right = radius * left / length, radius * right / length
                for row in rows:
                    speeds[row] += response[row, first] * (left - values[first])
                    speeds[row] += response[row, second] * (right - values[second])
                values[first], values[second] = left, right
            exits[env, sweep] = force[env]
    return force, velocity, live, exits


def _reference_check(inputs, iterations):
    original = [array.copy() for array in inputs]
    expected = _reference(*inputs, iterations)
    with np.errstate(all='raise'):
        result = pgs_contact_sweep(*inputs, iterations)
        repeated = pgs_contact_sweep(*inputs, iterations)
    for actual, saved in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(actual, saved)
    for actual, again in zip(result, repeated, strict=True):
        np.testing.assert_array_equal(actual, again, strict=True)
    force, velocity, live, exits = result
    np.testing.assert_array_equal(live, expected[2], strict=True)
    for actual, target in ((force, expected[0]), (exits, expected[3])):
        testing.assert_fields({'efc_force': actual}, {'efc_force': target}, 'solve_cg@training', dtype=inputs[0].dtype)
    if inputs[0].dtype == np.float32:
        matrix, bias = inputs[:2]
        rows = np.repeat(expected[2], 3, axis=1)
        response = np.where(rows[:, :, None] & rows[:, None, :], matrix, 0).astype(np.float64)
        magnitude = np.einsum('eij,ej->ei', np.abs(response), np.abs(expected[0].reshape(rows.shape)))
        scale = magnitude.reshape(bias.shape) + np.abs(np.where(expected[2][..., None], bias, 0)) + 1
        bound = 16 * np.finfo(np.float32).eps * scale
        error = np.abs(velocity - expected[1])
        assert np.all(error <= bound), f'max residual error/bound: {np.max(error / bound)}'
    else:
        testing.assert_fields({'efc_vel': velocity}, {'efc_vel': expected[1]}, 'constraint_contact_elliptic',
                              dtype=inputs[0].dtype)
    np.testing.assert_array_equal(force[~live], 0)
    np.testing.assert_array_equal(velocity[~live], 0)
    np.testing.assert_array_equal(exits.swapaxes(1, 2)[~live], 0)
    if iterations:
        np.testing.assert_array_equal(exits[:, -1], force)
    return result


@pytest.mark.parametrize('bias, friction, seed, expected', [
    ([-10, -6, 8], .5, [0, 0, 0], [10, 3, -4]),
    ([-5, -6, 8], 1, [10, 6, -8], [5, 3, -4]),
    ([2, -6, 8], 1, [10, 6, -8], [0, 0, 0]),
    ([-3, 1, 2], 0, [5, 1, 1], [3, 0, 0]),
    ([-5, 3, -4], 1, [2, -1, 0], [5, -3, 4]),
    ([-4, 0, 0], 1, [4, 3, 1], [4, 0, 0]),
    ([-4, -1, 2], 1, [4, 3, 1], [4, 1, -2]),
])
def test_current_disk(dtype, bias, friction, seed, expected):
    inputs = (np.eye(3, dtype=dtype)[None], np.array([[bias]], dtype), np.array([[friction]], dtype),
              np.array([[seed]], dtype), np.array([[True]]))
    force, velocity, _, _ = _reference_check(inputs, 1)
    np.testing.assert_array_equal(force[0, 0], expected)
    np.testing.assert_array_equal(velocity[0, 0], np.add(expected, bias))


def test_project_before_next_contact(dtype):
    matrix = 2 * np.eye(6, dtype=dtype)
    matrix[1, 3] = matrix[3, 1] = 1
    bias = np.array([[[-4, -12, -16], [-6, 0, 0]]], dtype)
    inputs = (matrix[None], bias, np.array([[2.5, 0]], dtype), np.zeros_like(bias), np.array([[True, True]]))
    force, velocity, _, _ = _reference_check(inputs, 1)
    np.testing.assert_array_equal(force[0], [[2, 3, 4], [1.5, 0, 0]])
    np.testing.assert_array_equal(velocity[0], [[0, -4.5, -8], [0, 0, 0]])


@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_cross_response(dtype, iterations):
    matrix = np.array([[[4, 1, -1], [1, 2, .5], [-1, .5, 4]]], dtype)
    inputs = (matrix, np.array([[[-8, -3, 2]]], dtype), np.array([[2]], dtype),
              np.array([[[0, 2, 1]]], dtype), np.array([[True]]))
    force, _, _, exits = _reference_check(inputs, iterations)
    if iterations:
        np.testing.assert_array_equal(exits[0, 0, 0], [1.75, .375, -.3125])
    else:
        np.testing.assert_array_equal(force, inputs[3])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 6])
def test_shared_response(dtype, nenv, iterations):
    rng = np.random.default_rng(17)
    basis = rng.uniform(-.3, .3, (nenv, 9, 4))
    matrix = (basis @ basis.swapaxes(1, 2) + 2 * np.eye(9)).astype(dtype)
    bias = rng.uniform(-5, 5, (nenv, 3, 3)).astype(dtype)
    bias[..., 0] = -np.abs(bias[..., 0])
    friction = rng.uniform(.1, .7, (nenv, 3)).astype(dtype)
    seed = rng.uniform(-1, 1, bias.shape).astype(dtype)
    valid = np.ones((nenv, 3), bool)
    valid[1::3, 1] = False
    valid[2::3] = False
    matrix[3::4, 4, 4] = 0
    padded = np.repeat(~valid, 3, axis=1)
    matrix[padded[:, :, None] | padded[:, None, :]] = np.nan
    bias[~valid] = seed[~valid] = friction[~valid] = np.nan
    _reference_check((matrix, bias, friction, seed, valid), iterations)


@pytest.mark.parametrize('iterations', [0, 3])
def test_reference_empty(dtype, iterations):
    _reference_check((np.empty((7, 0, 0), dtype), np.empty((7, 0, 3), dtype), np.empty((7, 0), dtype),
                      np.empty((7, 0, 3), dtype), np.empty((7, 0), bool)), iterations)


CASES = [
    ('outside', 1, 1), ('shrink', 1, 1), ('frictionless', 1, 1), ('inside', 1, 1),
    ('cross', 1, 0), ('cross', 1, 1), ('cross', 1, 3), ('commit', 1, 1),
    ('release', 1, 1), ('release', 1, 2), ('invalid', 7, 2), ('nonfinite', 7, 0),
    ('dense', 7, 0), ('dense', 7, 1), ('dense', 129, 2), ('dense', 7, 6),
]


def _inputs(case, nenv):
    contacts = 3 if case in ('dense', 'invalid', 'nonfinite') else 2 if case in ('commit', 'release') else 1
    rows = 3 * contacts
    matrix = np.tile(np.eye(rows, dtype=np.float32), (nenv, 1, 1))
    bias = np.tile(np.array([-10, -6, 8], np.float32), (nenv, contacts, 1))
    friction = np.full((nenv, contacts), .5, np.float32)
    impulse = np.zeros_like(bias)
    valid = np.ones_like(friction, bool)
    if case in ('shrink', 'frictionless', 'inside'):
        impulse[:] = [10, 6, -8]
        bias[..., 0] = -5
        friction[:] = {'shrink': 1, 'frictionless': 0, 'inside': 3}[case]
    elif case == 'cross':
        matrix[:] = [[4, 1, -1], [1, 2, .5], [-1, .5, 4]]
        bias[:] = [-8, -3, 2]
        friction[:] = 2
        impulse[:] = [0, 2, 1]
    elif case == 'commit':
        matrix *= 2
        matrix[:, 1, 3] = matrix[:, 3, 1] = 1
        bias[:] = [[-4, -12, -16], [-6, 0, 0]]
        friction[:] = [2.5, 0]
    elif case == 'release':
        matrix *= 2
        matrix[:, 0, 3] = matrix[:, 3, 0] = 1
        bias[:] = [[-2, -6, -8], [-9, 0, 0]]
        friction[:] = 5
    elif case in ('dense', 'invalid', 'nonfinite'):
        rng = np.random.default_rng(17)
        basis = rng.uniform(-.3, .3, (nenv, rows, 4))
        matrix[:] = basis @ basis.swapaxes(1, 2) + 2 * np.eye(rows)
        bias[:] = rng.uniform(-5, 5, bias.shape)
        bias[..., 0] = -np.abs(bias[..., 0])
        friction[:] = rng.uniform(.1, .7, friction.shape)
        impulse[:] = rng.uniform(-1, 1, impulse.shape)
        valid[1::3, 1] = False
        valid[2::3] = False
        matrix[3::4, 4, 4] = 0
        valid[-1] = True
        if case == 'invalid':
            for axis in range(3):
                matrix[axis + 3, axis, axis] = -axis
            matrix[-1, 8, 8] = np.nan
        if case == 'nonfinite':
            bias[0, 0] = [np.nan, np.inf, -np.inf]
        padding = np.repeat(~valid, 3, axis=1)
        matrix[padding[:, :, None] | padding[:, None, :]] = np.nan
        bias[~valid] = impulse[~valid] = np.nan
        friction[~valid] = np.inf
    return matrix, bias, friction, impulse, valid


def _compare(field, actual, target, scale=None):
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    if not target.size:
        return
    if scale is None:
        scale = 1 + np.abs(target.astype(np.float64))
    ratio = np.zeros(target.shape, np.float64)
    ratio[finite] = np.abs(actual[finite].astype(np.float64) - target[finite]) / scale[finite]
    index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    bound_ratio = ratio.max() / (16 * np.finfo(np.float32).eps)
    summary = f'{field} ratio={ratio.max():.12g} bound_ratio={bound_ratio:.12g} env={index[0]} index={index}'
    assert bound_ratio <= 1, summary


def _check(case, inputs, iterations, result):
    matrix, bias, _, _, valid = inputs
    force, velocity, live, exits = result
    expected = reference(*inputs, iterations)
    np.testing.assert_array_equal(live, expected[2], strict=True)
    rows = np.repeat(expected[2], 3, axis=1)
    response = np.where(rows[:, :, None] & rows[:, None, :], matrix, 0).astype(np.float64)
    terms = np.einsum('eij,ej->ei', np.abs(response), np.abs(expected[0].reshape(rows.shape)))
    scale = terms.reshape(bias.shape) + np.abs(np.where(live[..., None], bias, 0).astype(np.float64)) + 1
    _compare('impulse', force, expected[0])
    _compare('velocity', velocity, expected[1], scale * max(iterations, 1))
    _compare('exits', exits, expected[3])
    np.testing.assert_array_equal(force[~live], 0)
    np.testing.assert_array_equal(velocity[~live], 0)
    np.testing.assert_array_equal(exits.swapaxes(1, 2)[~live], 0)
    if iterations:
        np.testing.assert_array_equal(exits[:, -1], force, strict=True)
    else:
        np.testing.assert_array_equal(force, expected[0], strict=True)
    if case == 'release':
        np.testing.assert_array_equal(exits[0, 0], [[1, 3, 4], [4, 0, 0]])
        if iterations == 2:
            np.testing.assert_array_equal(force[0], [[0, 0, 0], [4.5, 0, 0]])
    elif case == 'commit':
        np.testing.assert_array_equal(expected[0][0], [[2, 3, 4], [1.5, 0, 0]])
        np.testing.assert_array_equal(force[0, 1, 1:], 0)
    elif case == 'cross' and iterations:
        np.testing.assert_array_equal(exits[0, 0, 0], [1.75, .375, -.3125])
    elif case == 'frictionless':
        np.testing.assert_array_equal(force[..., 1:], 0)
    elif case == 'invalid':
        assert not live[3:6, 0].any() and not live[-1, -1] and valid[-1, -1]


@pytest.mark.simulator
@pytest.mark.parametrize('case, nenv, iterations', CASES)
def test_sweeps(case, nenv, iterations):
    import nki

    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_contact_sweep import kernel as pgs_contact_sweep

    inputs = _inputs(case, nenv)
    with _testing.simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launches:
        result = pgs_contact_sweep.pgs_contact_sweep(*inputs, iterations)
    assert launches.call_count == (nenv + 127) // 128
    _check(case, inputs, iterations, result)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['matrix', 'bias', 'friction', 'impulse', 'valid'])
def test_runtime_ports(field):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_contact_sweep import kernel as pgs_contact_sweep

    kernel = pgs_contact_sweep.build(ncontact=1, iterations=1)
    inputs = _inputs('cross', 7)
    data = SimpleNamespace(nenv=7, **dict(zip(kernel.reads, inputs, strict=True)))

    def run():
        args, = kernel.batches(data)
        with _testing.simulator_only():
            force, velocity, bits, exits = kernel.simulate_batch(*args)
        assert bits.dtype == np.int32
        np.testing.assert_array_equal(bits[:7, 0, 0], data.valid.astype(np.int32), strict=True)
        result = (force[:7, 0], velocity[:7, 0], bits[:7, 0, 0].astype(bool), exits[:7].reshape(7, 1, 1, 3))
        _check('runtime', inputs, 1, result)
        return result[0]

    before = run()
    if field == 'matrix':
        data.matrix[-1, 0, 0] = 8
    else:
        getattr(data, field)[-1] = 0
    after = run()
    np.testing.assert_array_equal(before[:-1], after[:-1])
    assert not np.array_equal(before[-1], after[-1])


@pytest.mark.simulator
@pytest.mark.parametrize('iterations', [0, 3])
def test_kernel_empty(iterations):
    from neuron_sim.solver.pgs.pgs_contact_sweep import kernel as pgs_contact_sweep

    inputs = (np.empty((7, 0, 0), np.float32), np.empty((7, 0, 3), np.float32), np.empty((7, 0), np.float32),
              np.empty((7, 0, 3), np.float32), np.empty((7, 0), bool))
    _check('empty', inputs, iterations, pgs_contact_sweep.pgs_contact_sweep(*inputs, iterations))


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    return compiled.fresh()


@pytest.mark.compiled
@pytest.mark.parametrize('case, nenv, iterations', CASES)
def test_compiled_sweeps(compiler, tmp_path, case, nenv, iterations):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_contact_sweep import kernel as pgs_contact_sweep

    inputs = _inputs(case, nenv)
    contacts = inputs[-1].shape[1]
    kernel = pgs_contact_sweep.build(ncontact=contacts, iterations=iterations)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == (9 if iterations else 8)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=True)))
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = compiler.instruction_counts(folder)
        assert size and counts['TENSOR_REDUCE'] > 0
        assert len(outputs) == (4 if iterations else 3)
        for output in outputs[:2]:
            assert output.shape == (128, 1, 1, 3 * contacts) and output.dtype == np.float32
        assert outputs[2].shape == (128, 1, 1, contacts) and outputs[2].dtype == np.int32
        assert np.isin(outputs[2], [0, 1]).all()
        if iterations:
            assert outputs[3].shape == (128, 1, iterations, 3 * contacts) and outputs[3].dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    arrays = [np.concatenate(parts)[:nenv] for parts in zip(*batches, strict=True)]
    force, velocity = (array.reshape(nenv, contacts, 3) for array in arrays[:2])
    live = arrays[2].reshape(nenv, contacts).astype(bool)
    history = arrays[3] if iterations else np.empty(0, np.float32)
    _check(case, inputs, iterations, (force, velocity, live, history.reshape(nenv, iterations, contacts, 3)))
