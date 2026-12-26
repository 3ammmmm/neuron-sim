"""Independent polynomial differences and dense impulse-space elimination.

Compare both NKI execution levels with the independent float32 tendon solver.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_tendon_coupling.reference import solve
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


@pytest.mark.parametrize('delta', [-0.75, 0, 0.5])
def test_length_difference(delta):
    base = np.array([2., 3.])
    lengths = np.array([2.25, 3. + delta])
    arms = np.array([[1., -2., 0.], [0.5, 1., -1.]])
    coeff = np.array([[0.25, -1., 0.5, 2., -0.5]])

    def gap(displacement):
        first, second = lengths + arms @ displacement - base
        return first - sum(value * second**degree for degree, value in enumerate(coeff[0]))

    step = 1 / 64
    expected = []
    for shift in step * np.eye(3):
        expected.append((gap(-2 * shift) - 8 * gap(-shift) + 8 * gap(shift) - gap(2 * shift)) / (12 * step))
    active, pos, jac, *_ = solve(lengths[None], arms[None], np.zeros((1, 3)), np.eye(3)[None], base,
                                 np.array([0]), np.array([1]), coeff, np.ones((1, 1), bool), 0)
    assert active.item()
    assert pos.item() == gap(np.zeros(3))
    np.testing.assert_array_equal(jac[0, 0], expected)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('second', [-1, 1])
def test_single_or_stationary(dtype, second):
    result = solve(np.array([[4., 3.]], dtype), np.array([[[2.], [7.]]], dtype), np.array([[1.]], dtype),
                   np.array([[[0.5]]], dtype), np.array([2., 2.], dtype), np.array([0]), np.array([second]),
                   np.array([[0.5, -2., 1., 0., 0.]], dtype), np.array([[True]]), 3, efc_R=2, gain=2)
    gap = 1.5 if second == -1 else 2.5
    impulse = -(2 + 2 * gap) / 4
    expected = ([[True]], [[gap]], [[[2]]], [[impulse]], [[1 + impulse]], [[2 + 2 * impulse]], [[0]])
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('compliance', [0., 0.75])
def test_no_response_and_disabled(dtype, compliance):
    velocity = np.array([[2., -3.]], dtype)
    with np.errstate(all='raise'):
        result = solve(np.array([[3., 1., 2.]], dtype), np.array([[[1., 1.], [1., 1.], [0., 2.]]], dtype),
                       velocity, np.array([[[1., 0.], [0., 0.]]], dtype), np.zeros(3, dtype),
                       np.array([0, 2, 1]), np.array([1, -1, -1]), np.tile(np.array([0, 1, 0, 0, 0], dtype), (3, 1)),
                       np.array([[True, True, False]]), 2, efc_R=compliance)
    for index, actual in enumerate(result):
        np.testing.assert_array_equal(actual, [[2., -3.]] if index == 4 else 0)


def _dense(lengths, arms, initial, inverse, base, first, second, coeff, enabled, rounds, regularizer):
    offset = lengths - base
    pos = offset[first].copy()
    jac = arms[first].copy()
    for row, other in enumerate(second):
        poly = np.polynomial.Polynomial(coeff[row])
        if other < 0:
            pos[row] -= poly(0)
        else:
            pos[row] -= poly(offset[other])
            jac[row] -= poly.deriv()(offset[other]) * arms[other]

    matrix = jac @ inverse @ jac.T
    active = enabled & (matrix.diagonal() > 0)
    matrix += np.diag(regularizer)
    free = jac @ initial + 2 * pos
    impulse = np.zeros(len(first))
    for _ in range(rounds):
        for row in np.flatnonzero(active):
            others = sum(matrix[row, col] * impulse[col] for col in range(len(first)) if col != row)
            impulse[row] = -(free[row] + others) / matrix[row, row]
    velocity = initial + inverse @ jac.T @ impulse
    pos[~active] = 0
    jac[~active] = 0
    speed = jac @ velocity
    residual = speed + 2 * pos + regularizer * impulse
    terms = abs(jac * velocity).sum(axis=1) + abs(2 * pos) + abs(regularizer * impulse)
    return active, pos, jac, impulse, velocity, speed, residual, terms


@pytest.mark.parametrize('dtype, count', [(np.float64, 7), (np.float32, 129)])
@pytest.mark.parametrize('rounds', range(6))
def test_dense_sweep(dtype, count, rounds):
    rng = np.random.default_rng(89)
    base = np.array([2., 3., 1.], dtype)
    lengths = np.tile(base + 0.5, (count, 1))
    arms = np.tile(np.array([[2, 1, 1], [1, 0, 1], [1, 1, 0]], dtype), (count, 1, 1))
    initial = rng.integers(-8, 9, (count, 3)).astype(dtype) / 4
    inverse = np.tile(np.eye(3, dtype=dtype), (count, 1, 1))
    first = np.array([0, 0, 1])
    second = np.array([1, 2, -1])
    coeff = np.array([[0.125, 0.5, 0, 0, 1], [-0.25, 0, 1, 0, 0], [0.25, 1, 2, 3, 4]], dtype)
    enabled = np.ones((count, 3), bool)
    enabled[1::4, 1] = False
    enabled[2] = False
    regularizer = np.full((count, 3), 2., dtype)
    if dtype == np.float32:
        lengths += rng.uniform(-0.4, 0.4, lengths.shape)
        arms += rng.uniform(-0.25, 0.25, arms.shape)
        factor = inverse + rng.uniform(-0.2, 0.2, inverse.shape)
        inverse[:] = factor @ factor.swapaxes(1, 2)
        regularizer[:] = rng.uniform(0.5, 2, regularizer.shape)
        coeff[1, 3] = -0.375

    samples = (lengths, arms, initial, inverse)
    reference = [_dense(*(field[env].astype(float) for field in samples), base.astype(float), first, second,
                        coeff.astype(float), enabled[env], rounds, regularizer[env].astype(float))
                 for env in range(count)]
    expected = [np.stack(field) for field in zip(*reference, strict=True)]
    for field in (*samples, base, first, second, coeff, enabled, regularizer):
        field.flags.writeable = False
    actual = solve(*samples, base, first, second, coeff, enabled, rounds, gain=2, efc_R=regularizer)
    np.testing.assert_array_equal(actual[0], expected[0], strict=True)
    names = ('efc_pos', 'efc_J', 'impulse', 'qvel', 'efc_vel', 'residual')
    for name, value, target in zip(names, actual[1:], expected[1:-1], strict=True):
        assert value.dtype == dtype
        assert value.shape == target.shape
        if name != 'qvel':
            np.testing.assert_array_equal(value[~enabled], 0)
        if dtype == np.float64:
            np.testing.assert_array_equal(value, target)
        else:
            scale = (1 + expected[-1]) * max(1, rounds) if name == 'residual' else 1 + abs(target)
            ratio = abs(value - target) / (16 * np.finfo(dtype).eps * scale)
            assert ratio.max() <= 1


CASES = [('single', 1, 1, 3), ('stationary', 1, 1, 3), ('null', 7, 1, 2), ('initial', 7, 1, 0),
         ('shared', 7, 1, 1), ('nonlinear', 129, 1, 3), ('grouped', 129, 2, 5)]


def _case(name, count):
    rng = np.random.default_rng(189)
    base = np.array([2, 3, 1], 'f')
    first = [0, 0, 1]
    second = [1, 2, -1]
    coeff = [[.125, .5, -.25, .375, 1], [-.25, 0, 1, -.375, 0], [.25, 1, 2, 3, 4]]
    lengths = base + rng.uniform(-.75, .75, (count, 3)).astype('f')
    arms = np.array([[2, 1, 1], [1, 0, 1], [1, 1, 0]], 'f') + rng.uniform(-.25, .25, (count, 3, 3)).astype('f')
    velocity = rng.uniform(-1, 1, (count, 3)).astype('f')
    factor = np.eye(3, dtype='f') + rng.uniform(-.2, .2, arms.shape).astype('f')
    inverse = factor @ factor.swapaxes(1, 2)
    enabled = np.ones((count, 3), bool)
    enabled[1::4, 1] = False
    enabled[2::8] = False
    regularizer = rng.uniform(.25, 2, enabled.shape).astype('f')
    regularizer[::3, 0] = 0
    gain = rng.uniform(.5, 2, enabled.shape).astype('f')
    if name in ('single', 'stationary'):
        base = np.array([2, 2], 'f')
        first, second = [0], [-1 if name == 'single' else 1]
        coeff = [[.5, -2, 1, 0, 0]]
        lengths = np.array([[4, 3]], 'f')
        arms = np.array([[[2], [7]]], 'f')
        velocity = np.ones((1, 1), 'f')
        inverse = np.array([[[.5]]], 'f')
        enabled = np.ones((1, 1), bool)
        regularizer = gain = np.full((1, 1), 2, 'f')
    elif name == 'null':
        first, second = [0, 2, 1], [1, -1, -1]
        coeff = [[0, 1, 0, 0, 0]] * 3
        arms[:] = [[1, 1, 0], [1, 1, 0], [0, 2, 1]]
        inverse[:] = np.diag([1, 0, 0])
        enabled[:] = [True, True, False]
        regularizer[0] = 0
    data = SimpleNamespace(nenv=count, ten_length=lengths, ten_J=arms, qvel=velocity, inv_mass=inverse,
                           eq_active=enabled, efc_R=regularizer, gain=gain)
    return data, base, np.array(first), np.array(second), np.array(coeff, 'f')


def _check(data, actual, expected, steps):
    active, pos, jac, impulse, velocity, speed, residual = expected
    np.testing.assert_array_equal(actual[0], active)
    dead = ~active.any(axis=1)
    np.testing.assert_array_equal(actual[4][dead], data.qvel[dead])
    if not steps:
        np.testing.assert_array_equal(actual[3], 0)
        np.testing.assert_array_equal(actual[4], data.qvel)
    terms = (abs(jac.astype(float) * velocity[:, None, :]).sum(axis=2) + abs(data.gain.astype(float) * pos)
             + abs(data.efc_R.astype(float) * impulse))
    ratios = {}
    for index, name in enumerate(('efc_pos', 'efc_J', 'impulse', 'qvel', 'efc_vel', 'residual'), 1):
        result, target = actual[index], expected[index].astype(float)
        assert np.isfinite(result).all()
        if name != 'qvel':
            np.testing.assert_array_equal(result[~active], 0)
        scale = (1 + terms) * max(1, steps) if name == 'residual' else 1 + abs(target)
        ratio = abs(result - target) / (16 * np.finfo(np.float32).eps * scale)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('name,count,group,steps', CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_coupling(tmp_path, name, count, group, steps, level):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_tendon_coupling import kernel as pgs_tendon_coupling

    data, base, first, second, coeff = _case(name, count)
    kernel = pgs_tendon_coupling.build(G=group, nv=data.qvel.shape[1], tendon_length0=base, eq_obj1id=first,
                                       eq_obj2id=second, eq_data=coeff, iterations=steps)
    assert kernel.reads == ('ten_length', 'ten_J', 'qvel', 'inv_mass', 'eq_active', 'efc_R', 'gain')
    assert kernel.writes == ('active', 'efc_pos', 'efc_J', 'impulse', 'qvel', 'efc_vel', 'residual')
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    expected = solve(data.ten_length, data.ten_J, data.qvel, data.inv_mass, base, first, second, coeff,
                     data.eq_active, steps, efc_R=data.efc_R, gain=data.gain)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(index)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                outputs, seconds, counts = compile_program(kernel, args, folder)
            report = resources(folder)
            assert counts['TENSOR_TENSOR'] > 0
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA'] == 14
        for field, target in zip(outputs, expected, strict=True):
            tail = target.shape[1:] if target.ndim == 3 else (1, target.shape[1])
            assert field.shape == (128, group, *tail)
            assert field.dtype == (np.int32 if target.dtype == bool else np.float32)
        batches.append(outputs)
    assert len(batches) == (count + 128 * group - 1) // (128 * group)
    actual = tuple(np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
                   for parts, target in zip(zip(*batches, strict=True), expected, strict=True))
    _check(data, actual, expected, steps)
    if name in ('single', 'stationary'):
        gap = 1.5 if name == 'single' else 2.5
        impulse = -(2 + 2 * gap) / 4
        for result, value in zip(actual, (1, gap, 2, impulse, 1 + impulse, 2 + 2 * impulse, 0), strict=True):
            np.testing.assert_array_equal(result, value)
