"""Polynomial probes and a dense row-space reference for joint impulses.

Same float32 inputs through the NKI simulator and the lowered trn2 program.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_polynomial_joint.reference import PolynomialJointResult, run
from tests.support import compiled

CASES = {
    'empty': ([], 2),
    'signed': ([(0, 1)], 1),
    'fixed': ([(-1, 1), (2, -1), (-1, -1)], 2),
    'coincident': ([(1, 1), (0, 1)], 1),
    'warm': ([(0, 1), (1, 2), (2, 0)], 0),
    'ordered': ([(0, 1), (1, 2)], 1),
    'shared': ([(0, 1), (1, 2), (2, 0), (2, -1)], 3),
    'rounded': ([(0, -1)], 1),
}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('coef', [
    [1, 0, 0, 0, 0], [-1, -2, 0, 0, 0], [0, 0, 3, 0, 0],
    [0, 0, 0, -1, 0], [0, 0, 0, 0, 2], [1, -2, 0.5, 3, -0.25],
])
def test_polynomial_derivative(dtype, coef):
    argument = np.linspace(-2, 2, 129, dtype=np.float64)
    qpos = np.column_stack((1 - argument, argument)).astype(dtype)
    qvel = np.broadcast_to(np.array([0.5, -2], dtype), qpos.shape)
    result = run(qpos, qvel, np.ones_like(qpos), [[0, 1]], [coef], np.ones((129, 1), bool),
                 np.zeros((129, 1), dtype), 0.25, 0.125, 0)
    polynomial = np.polynomial.Polynomial(coef)
    step = 1 / 64
    outer = polynomial(argument + 2 * step) - polynomial(argument - 2 * step)
    inner = polynomial(argument + step) - polynomial(argument - step)
    difference = (8 * inner - outer) / (12 * step)
    slope = polynomial.deriv()(argument)
    error = 1 - argument - polynomial(argument)
    np.testing.assert_array_equal(result.derivative[:, 0], difference)
    np.testing.assert_array_equal(result.derivative[:, 0], slope)
    np.testing.assert_array_equal(result.efc_J[:, 0, 0], 1)
    np.testing.assert_array_equal(result.efc_J[:, 0, 1], -slope)
    np.testing.assert_array_equal(result.efc_vel[:, 0], 0.5 + 2 * slope)
    _check(result.efc_pos[:, 0], error, abs(error), 1)
    _check(result.target[:, 0], -2 * error, abs(2 * error), 1)
    np.testing.assert_array_equal(result.efc_pos[:, 0], error.astype(dtype))
    np.testing.assert_array_equal(result.target[:, 0], (-2 * error).astype(dtype))


def _dense(qpos, qvel, inv_mass, pairs, coefficients, active, seed, rounds):
    jac = np.zeros((len(pairs), len(qpos)))
    error = np.zeros(len(pairs))
    slope = np.zeros_like(error)
    for row, (first, second) in enumerate(pairs):
        if not active[row]:
            continue
        argument = qpos[second] if second >= 0 else 0
        polynomial = np.poly1d(coefficients[row, ::-1])
        error[row] = (qpos[first] if first >= 0 else 0) - polynomial(argument)
        slope[row] = np.polyder(polynomial)(argument)
        if first >= 0:
            jac[row, first] = 1
        if second >= 0:
            jac[row, second] -= slope[row]

    matrix = jac @ np.diag(inv_mass) @ jac.T
    target = -2 * error
    speed = jac @ qvel
    rhs = target - speed
    live = matrix.diagonal() > 0
    impulse = np.where(live, seed, 0)
    coupling = matrix - np.diag(matrix.diagonal())
    for _ in range(rounds):
        for row in np.flatnonzero(live):
            impulse[row] = (rhs[row] - coupling[row] @ impulse) / matrix[row, row]
    response = np.diag(inv_mass) @ jac.T
    velocity = qvel + response @ impulse
    residual = matrix @ impulse - rhs
    scales = (abs(impulse), abs(qvel) + abs(response) @ abs(impulse), abs(matrix) @ abs(impulse) + abs(rhs))
    return (error, slope, jac, speed, target, matrix.diagonal(), live, impulse, velocity, residual), scales


def _check(actual, expected, scale, rounds):
    bound = 16 * np.finfo(actual.dtype).eps * max(1, rounds) * (scale + 1)
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 2, 5])
def test_dense_shared_joints(dtype, nenv, rounds):
    rng = np.random.default_rng(62)
    pairs = np.array([[0, 1], [1, 2], [3, 1], [2, -1], [-1, 3]])
    coef = np.array([[0.25, 1, -0.25, 0.5, -0.125], [0, -0.5, 0, 0, 0], [0, 0, 1, 0, 0],
                     [-0.5, 2, 3, 1, 1], [0.25, 1, 0, 0.25, 0]], dtype)
    qpos = rng.integers(-8, 9, (nenv, 4)).astype(dtype) / 8
    qvel = rng.integers(-8, 9, (nenv, 4)).astype(dtype) / 8
    inv_mass = rng.integers(2, 9, (nenv, 4)).astype(dtype) / 4
    inv_mass[1::3, 2] = 0
    active = np.ones((nenv, len(pairs)), bool)
    active[1::4, 1] = False
    active[2::7] = False
    seed = rng.integers(-8, 9, active.shape).astype(dtype) / 16
    inputs = qpos, qvel, inv_mass, pairs, coef, active, seed
    before = [field.copy() for field in inputs]
    with np.errstate(all='raise'):
        result = run(*inputs, beta=0.25, dt=0.125, iterations=rounds)
    for field, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(field, original)
    for field in result:
        assert field.dtype == (bool if field is result.responding else dtype)
    for env in range(nenv):
        expected, scales = _dense(qpos[env].astype(float), qvel[env].astype(float), inv_mass[env].astype(float),
                                  pairs, coef.astype(float), active[env], seed[env].astype(float), rounds)
        for actual, reference in zip(result[:5], expected[:5], strict=True):
            np.testing.assert_array_equal(actual[env], reference)
        _check(result.diagonal[env], expected[5], expected[5], 1)
        np.testing.assert_array_equal(result.responding[env], expected[6])
        np.testing.assert_array_equal(result.diagonal[env, ~expected[6]], 0)
        for actual, reference, scale in zip(result[7:], expected[7:], scales, strict=True):
            _check(actual[env], reference, scale, 1 if actual is result.impulse else rounds)
        fixed = inv_mass[env] == 0
        np.testing.assert_array_equal(result.qvel[env, fixed], qvel[env, fixed])
        np.testing.assert_array_equal(result.impulse[env, ~expected[6]], 0)
        np.testing.assert_array_equal(result.residual[env, ~expected[6]], expected[-1][~expected[6]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_zero_response(dtype, rounds):
    qpos = np.array([[2, 0], [3, 1]], dtype)
    qvel = np.array([[-2, 3], [4, 5]], dtype)
    with np.errstate(all='raise'):
        result = run(qpos, qvel, np.array([[0, 1], [0, 0]], dtype), [[0, 1]], [1, 0, 1, 0, 0],
                     np.ones((2, 1), bool), np.full((2, 1), 21, dtype), 1, 1, rounds)
    np.testing.assert_array_equal(result.derivative, [[0], [2]])
    np.testing.assert_array_equal(result.responding, False)
    np.testing.assert_array_equal(result.diagonal, 0)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.qvel, qvel)
    np.testing.assert_array_equal(result.residual, [[-1], [-5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_actual_rounded_increment(dtype):
    tiny = np.finfo(dtype).eps / 4
    result = run(np.zeros((1, 1), dtype), np.array([[-1]], dtype), np.ones((1, 1), dtype), [[0, -1]],
                 [tiny, 0, 0, 0, 0], np.ones((1, 1), bool), np.ones((1, 1), dtype), 1, 1, 1)
    np.testing.assert_array_equal(result.impulse, [[1]])
    np.testing.assert_array_equal(result.qvel, [[0]])
    np.testing.assert_array_equal(result.residual, [[-tiny]])


def _inputs(case, nenv):
    pairs, iterations = CASES[case]
    topology = np.array(pairs, np.int32).reshape(-1, 2)
    rng = np.random.default_rng(162 + nenv)

    def values(width):
        return rng.uniform(-1, 1, (nenv, width)).astype(np.float32)

    rows = len(pairs)
    qpos, qvel = values(3), values(3)
    mass = abs(values(3)) + .5
    coef = values(rows * 5).reshape(nenv, rows, 5) / 2
    active = np.ones((nenv, rows), bool)
    seed = values(rows)
    active[3::7, 0::2] = False
    active[5::11] = False
    mass[4::9, 1] = 0
    mass[6::13] = 0
    beta, dt = .25, .125
    if case == 'signed':
        coef[:] = [.125, 0, .5, 0, .25]
        for field in (qpos, qvel, mass, seed):
            field[1] = field[0]
        qpos[:, 1] = np.resize([-.75, .75, 0.], nenv)
        mass[2::3, 0] = 0
    elif case == 'coincident':
        coef[::2, 0] = [1, 1, 0, 0, 0]
    elif case == 'ordered':
        coef[:] = [0, 1, 0, 0, 0]
        qpos[0] = [-1, 0, 2]
        qvel[0], mass[0], seed[0] = 0, 1, 0
    elif case == 'rounded':
        qpos[:], qvel[:], mass[:], seed[:] = 0, -1, 1, 1
        coef[:] = [np.finfo(np.float32).eps / 4, 0, 0, 0, 0]
        beta, dt = 1., 1.
    elif case == 'warm':
        beta, dt = .3, .17
        mass[:] = 1
    data = SimpleNamespace(nenv=nenv, qpos=qpos, qvel=qvel, inv_mass=mass, polycoef=coef, efc_active=active,
                           warmstart=seed, beta=np.full(nenv, beta, np.float32), dt=np.full(nenv, dt, np.float32))
    return data, topology, iterations


def _kernel_check(case, data, topology, iterations, actual):
    ref = run(data.qpos, data.qvel, data.inv_mass, topology, data.polycoef, data.efc_active,
              data.warmstart, data.beta[0], data.dt[0], iterations)
    np.testing.assert_array_equal(actual.responding, ref.responding)
    fixed = data.inv_mass == 0
    np.testing.assert_array_equal(actual.qvel[fixed], data.qvel[fixed])
    dead = ~ref.responding
    np.testing.assert_array_equal(actual.impulse[dead], 0)
    np.testing.assert_array_equal(actual.residual[dead], ref.residual[dead])
    np.testing.assert_array_equal(actual.qvel[dead.all(axis=1)], data.qvel[dead.all(axis=1)])
    if iterations == 0:
        np.testing.assert_array_equal(actual.impulse, ref.impulse)
    if case == 'ordered':
        np.testing.assert_array_equal(actual.impulse[0], [1, 2.5])
        np.testing.assert_array_equal(actual.qvel[0], [1, 1.5, -2.5])
    if case == 'rounded':
        np.testing.assert_array_equal(actual.qvel, ref.qvel)
        np.testing.assert_array_equal(actual.residual, ref.residual)
    if case == 'signed' and data.nenv > 1:
        np.testing.assert_array_equal(actual.derivative[:3, 0], [-1.171875, 1.171875, 0])
        np.testing.assert_array_equal(actual.efc_pos[0], actual.efc_pos[1])
        assert actual.impulse[0, 0] != actual.impulse[1, 0]
    jac = abs(ref.efc_J.astype(float))
    scales = {
        'qvel': abs(data.qvel.astype(float)) + (jac * data.inv_mass[:, None] * abs(ref.impulse[..., None])).sum(1),
        'residual': (jac * abs(ref.qvel[:, None])).sum(2) + abs(ref.target.astype(float)),
    }
    worst = (0., '', 0)
    max_abs = 0.
    for name, result, expected in zip(ref._fields, actual, ref, strict=True):
        if name == 'responding' or not expected.size:
            continue
        assert result.dtype == expected.dtype == np.float32
        if name != 'qvel':
            np.testing.assert_array_equal(result[~data.efc_active], 0)
        scale = scales.get(name, abs(expected.astype(float)))
        rounds = max(1, iterations) if name in scales else 1
        difference = abs(result.astype(float) - expected)
        max_abs = max(max_abs, difference.max())
        ratio = difference / (16 * np.finfo(np.float32).eps * rounds * (scale + 1))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, result[index], expected[index], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(index[0])))


def _compiled(kernel, args, folder):
    compiler = compiled.fresh()
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    return outputs


def _exercise(case, nenv, group, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_polynomial_joint import kernel as joint

    data, topology, iterations = _inputs(case, nenv)
    kernel = joint.build(G=group, njoint=3, joint_id=topology, iterations=iterations)
    assert kernel.writes == PolynomialJointResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if folder is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, folder / str(index))
        if not len(topology):
            assert outputs.shape == (128, group, 1, 3)
            batches.append((outputs,))
        else:
            for name, tile in zip(kernel.writes, outputs, strict=True):
                tail = (1, 3) if name == 'qvel' else (len(topology), 3 if name == 'efc_J' else 1)
                assert tile.shape == (128, group, *tail)
                assert tile.dtype == (np.int32 if name == 'responding' else np.float32)
            batches.append(outputs)
    assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
    names = kernel.output_names or kernel.writes
    fields = dict(zip(names, zip(*batches, strict=True), strict=True))
    actual = []
    for name in kernel.writes:
        tail = (3,) if name == 'qvel' else ((len(topology), 3) if name == 'efc_J' else (len(topology),))
        if name in fields:
            actual.append(np.concatenate(fields[name]).reshape(-1, *tail)[:nenv])
        else:
            assert not len(topology) and name != 'qvel'
            actual.append(np.empty((nenv, *tail), np.int32 if name == 'responding' else np.float32))
    _kernel_check(case, data, topology, iterations, PolynomialJointResult(*actual))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('large', [False, True])
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_polynomial(case, large, level, tmp_path):
    nenv = 129 if large else (1 if case in ('rounded', 'ordered') else 7)
    group = 2 if large and case in ('warm', 'fixed', 'coincident', 'rounded') else 1
    _exercise(case, nenv, group, tmp_path if level == 'trn2' else None)


@pytest.mark.simulator
def test_nki_reject_missing_slope(monkeypatch):
    from neuron_sim.solver.pgs.pgs_polynomial_joint import kernel as joint

    original = joint._polynomial

    def broken(cx, argument, coef):
        value, slope = original(cx, argument, coef)
        cx.issue('fill', slope, slope, 0.)
        return value, slope

    monkeypatch.setattr(joint, '_polynomial', broken)
    with pytest.raises(AssertionError, match='Arrays are not equal'):
        _exercise('signed', 7, 1)
