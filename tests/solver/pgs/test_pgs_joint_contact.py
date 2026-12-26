"""Dense constraint-space replay and shared-body witnesses for joint/contact PGS.

Full joint/contact PGS exits at successive fixed sweep budgets on both NKI paths.
"""

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_joint_contact.reference import pgs_joint_contact
from neuron_sim.solver.pgs.pgs_joint_contact.reference import pgs_joint_contact as reference
from tests.constraint.core.test_efc_jac import compile_program

CASES = [('shared', 1), ('shared', 2), ('dense', 0), ('dense', 1), ('dense', 2), ('dense', 8),
         ('disjoint', 2), ('release', 1), ('empty', 0)]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _dense(cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active,
           contact_active, friction, impulse, iterations):
    free = cvel.astype(float).ravel()
    inverse = np.zeros((free.size, free.size))
    for body, mass in enumerate(inv_mass):
        offset = 6 * body
        inverse[offset:offset+3, offset:offset+3] = inv_inertia[body]
        inverse[offset+3:offset+6, offset+3:offset+6] = np.eye(3) * mass
    joint = np.r_[eq_active, limit_active]
    enabled = np.r_[joint, np.repeat(contact_active, 3)]
    jac = efc_J.astype(float)
    jac[~enabled] = 0
    matrix = jac @ inverse @ jac.T
    base = jac @ free + bias.astype(float)
    valid = enabled & (matrix.diagonal() > 0)
    for row in range(joint.size, valid.size, 3):
        valid[row:row+3] = all(valid[row:row+3])
    force = np.where(valid, impulse.astype(float), 0)
    for _ in range(iterations):
        for row in range(joint.size):
            if valid[row]:
                force[row] -= (matrix[row] @ force + base[row]) / matrix[row, row]
                if row >= eq_active.size:
                    force[row] = max(0, force[row])
        for block, mu in enumerate(friction):
            row = joint.size + 3 * block
            if not valid[row]:
                continue
            gap = matrix[row] @ force + base[row]
            force[row] = max(0, force[row] - gap / matrix[row, row])
            pair = slice(row + 1, row + 3)
            slip = (matrix @ force + base)[pair]
            trial = force[pair] - slip / matrix.diagonal()[pair]
            length = np.linalg.norm(trial)
            radius = mu * force[row]
            force[pair] = trial * (radius / length) if length > radius else trial
    velocity = free + inverse @ jac.T @ force
    return force, np.where(valid, matrix @ force + base, 0), valid, velocity.reshape(cvel.shape)


def _batch(dtype, count):
    rng = np.random.default_rng(420)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (count, *shape)).astype(dtype)

    cvel = sample(3, 6)
    mass = sample(3) + 1
    inertia = sample(3, 3, 3)
    inertia = inertia @ inertia.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    mass[:, 0] = 0
    inertia[:, 0] = 0
    jac = sample(10, 18)
    jac[:, 4:7, 12:] = 0
    jac[:, 7:, :6] = 0
    jac[:, 4:7, 3:6] = -np.eye(3)
    jac[:, 4:7, 9:12] = jac[:, 7:, 15:] = np.eye(3)
    jac[:, 7:, 9:12] = -np.eye(3)
    bias = sample(10)
    bias[:, [4, 7]] -= 0.75
    masks = rng.random((count, 6)) > 0.25
    masks[0] = masks[-1] = True
    masks[1:2] = False
    jac[2::5, [0, 3, 6], 6:] = 0
    enabled = np.concatenate((masks[:, :4], masks[:, 4:].repeat(3, axis=1)), axis=1)
    seed = abs(sample(10))
    seed[:, [5, 6, 8, 9]] = 0
    jac[~enabled] = bias[~enabled] = seed[~enabled] = np.nan
    friction = sample(2) + 0.5
    friction[~masks[:, 4:]] = np.nan
    return (cvel, mass, inertia, jac, bias, masks[:, :2], masks[:, 2:4], masks[:, 4:], friction, seed)


def _check(actual, expected):
    assert actual.shape == expected.shape
    error = abs(actual - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (abs(expected) + 1)
    assert np.all(error <= bound), np.max(error / bound)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 8])
def test_dense(dtype, count, iterations):
    data = _batch(dtype, count)
    for array in data:
        array.flags.writeable = False
    result = pgs_joint_contact(*data[:-1], iterations, data[-1])
    reference = [_dense(*env, iterations) for env in zip(*data, strict=True)]
    force, response, valid, velocity = map(np.stack, zip(*reference, strict=True))
    assert result.cvel.dtype == dtype
    _check(result.cvel, velocity)
    np.testing.assert_array_equal(result.cvel[:, 0], data[0][:, 0])
    np.testing.assert_array_equal(result.cvel[1:2], data[0][1:2])
    for family, rows in zip(result[:3], (slice(2), slice(2, 4), slice(4, 10)), strict=True):
        shape = (count, 2, 3) if family is result.contact else (count, 2)
        mask = valid[:, rows].reshape(shape)
        assert family.valid.dtype == bool
        np.testing.assert_array_equal(family.valid, mask[..., 0] if mask.ndim == 3 else mask)
        for actual, expected in ((family.impulse, force), (family.response, response)):
            assert actual.dtype == dtype
            np.testing.assert_array_equal(actual[~mask], 0)
            _check(actual, expected[:, rows].reshape(shape))


def test_split_solve_is_wrong(dtype):
    jac = np.eye(6, dtype=dtype)[None, [3, 3, 3, 4, 5]]
    bias = np.array([[1, -0.5, -1, 0, 0]], dtype=dtype)
    free = np.array([[[0, 0, 0, 0, 3, 4]]], dtype=dtype)
    active = np.ones((1, 1), bool)

    def solve(joints, contacts, rounds):
        return pgs_joint_contact(free, np.ones((1, 1), dtype), np.zeros((1, 1, 3, 3), dtype),
                                 jac, bias, joints, joints, contacts, np.array([[5]], dtype), rounds)

    first = solve(active, active, 1)
    np.testing.assert_array_equal(first.equality.impulse, [[-1]])
    np.testing.assert_array_equal(first.limit.impulse, [[1.5]])
    np.testing.assert_array_equal(first.contact.impulse, [[[0.5, -1.5, -2]]])
    np.testing.assert_array_equal(first.cvel, [[[0, 0, 0, 1, 1.5, 2]]])
    np.testing.assert_array_equal(first.equality.response, [[2]])
    np.testing.assert_array_equal(first.limit.response, [[0.5]])
    split = solve(active, ~active, 1).cvel + solve(~active, active, 1).cvel - free
    np.testing.assert_array_equal(split, [[[0, 0, 0, 1.5, 0, 0]]])
    assert not np.array_equal(first.cvel, split)
    second = solve(active, active, 2)
    np.testing.assert_array_equal(second.equality.impulse, [[-3]])
    np.testing.assert_array_equal(second.limit.impulse, [[3]])
    np.testing.assert_array_equal(second.contact.impulse, [[[1, -3, -4]]])
    np.testing.assert_array_equal(second.cvel, [[[0, 0, 0, 1, 0, 0]]])


def test_release_without_contacts(dtype):
    free = np.array([[[0, 0, 0, 2, 0, 0]]], dtype=dtype)
    empty = np.zeros((1, 0), bool)
    result = pgs_joint_contact(
        free, np.ones((1, 1), dtype), np.zeros((1, 1, 3, 3), dtype),
        np.eye(6, dtype=dtype)[None, 3:4], np.zeros((1, 1), dtype),
        empty, np.ones((1, 1), bool), empty, empty.astype(dtype), 1, np.array([[3]], dtype),
    )
    np.testing.assert_array_equal(result.limit.impulse, [[0]])
    np.testing.assert_array_equal(result.limit.response, [[2]])
    np.testing.assert_array_equal(result.cvel, free)
    assert result.contact.impulse.shape == (1, 0, 3)


@pytest.mark.parametrize('width', [0, 1])
def test_no_response(dtype, width):
    free = np.arange(6, dtype=dtype).reshape(1, 1, 6)
    mask = np.ones((1, width), bool)
    bias = np.full((1, 5 * width), -1, dtype)
    jac = np.eye(6, dtype=dtype)[None, :5 * width]
    result = pgs_joint_contact(free, np.zeros((1, 1), dtype), np.zeros((1, 1, 3, 3), dtype),
                               jac, bias, mask, mask, mask, mask.astype(dtype), 3, -bias)
    np.testing.assert_array_equal(result.cvel, free)
    for family in result[:3]:
        assert family.valid.shape == mask.shape
        assert not any(field.any() for field in family)


def test_negative_iterations(dtype):
    with pytest.raises(ValueError, match='iterations'):
        pgs_joint_contact(*_batch(dtype, 1)[:-1], -1)


def _inputs(case, rounds):
    if case == 'dense':
        arrays = _batch(np.float32, 129 if rounds == 8 else 7)
        return *arrays[:-1], rounds, arrays[-1]
    if case in ('release', 'empty'):
        empty = np.zeros((1, 0), bool)
        limit = np.ones((1, int(case == 'release')), bool)
        free = np.array([[[0, 0, 0, 2, 0, 0]]], np.float32)
        return (free, np.ones((1, 1), np.float32), np.zeros((1, 1, 3, 3), np.float32),
                np.eye(6, dtype=np.float32)[None, 3:3 + limit.size], np.zeros(limit.shape, np.float32),
                empty, limit, empty, empty.astype(np.float32), rounds, np.full(limit.shape, 3, np.float32))
    shared = case == 'shared'
    nenv, bodies = (1, 1) if shared else (7, 3)
    free = np.zeros((nenv, bodies, 6), np.float32)
    free[:, -1, 4:] = [3, 4]
    mass = np.ones((nenv, bodies), np.float32)
    jac = np.zeros((nenv, 5, 6 * bodies), np.float32)
    jac[:, 0, 3] = jac[:, 1, 3 if shared else 9] = 1
    jac[:, 2:, -3:] = np.eye(3)
    bias = np.tile(np.array([1, -.5, -1, 0, 0], np.float32), (nenv, 1))
    active = np.ones((nenv, 1), bool)
    limit = active.copy()
    friction = np.full((nenv, 1), 5, np.float32)
    if not shared:
        limit[1::2] = False
        bias[2, 1] = 1
        mass[3] = 0
        jac[4, 4] = 0
        friction[5] = 0
        friction[6] = .25
    return free, mass, np.zeros((nenv, bodies, 3, 3), np.float32), jac, bias, active, limit, active, friction, rounds


def _ratio(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    bound = 16 * np.finfo(np.float32).eps * (1 + abs(expected.astype(np.float64)))
    ratio = np.max(abs(actual - expected.astype(np.float64)) / bound, initial=0.)
    assert ratio <= 1, ratio
    return float(ratio)


def _kernel_check(case, rounds, inputs, actual):
    expected = reference(*inputs)
    free, mass, inertia = inputs[:3]
    fixed = (mass == 0) & ~inertia.any(axis=(-2, -1))
    np.testing.assert_array_equal(actual.cvel[fixed].view(np.uint32), free[fixed].view(np.uint32))
    idle = ~np.concatenate([family.valid for family in expected[:3]], axis=1).any(axis=1)
    np.testing.assert_array_equal(actual.cvel[idle].view(np.uint32), free[idle].view(np.uint32))
    ratios = [_ratio(actual.cvel, expected.cvel), 0., 0.]
    for got, want in zip(actual[:3], expected[:3], strict=True):
        assert got.valid.dtype == bool
        np.testing.assert_array_equal(got.valid, want.valid)
        for index, (values, target) in enumerate(zip(got[:2], want[:2], strict=True), 1):
            np.testing.assert_array_equal(values[~want.valid], 0.)
            ratios[index] = max(ratios[index], _ratio(values, target))
    if case == 'shared':
        scale = float(rounds)
        np.testing.assert_array_equal(actual.equality.impulse, [[1 - 2 * scale]])
        np.testing.assert_array_equal(actual.limit.impulse, [[1.5 * scale]])
        _ratio(actual.contact.impulse, np.array([[[.5, -1.5, -2]]], np.float32) * scale)
        _ratio(actual.cvel, np.array([[[0, 0, 0, 1, 3 - 1.5 * scale, 4 - 2 * scale]]], np.float32))
    if case == 'release':
        np.testing.assert_array_equal(actual.limit.impulse, [[0]])
        np.testing.assert_array_equal(actual.limit.response, [[2]])
        np.testing.assert_array_equal(actual.cvel, free)


@pytest.mark.simulator
@pytest.mark.parametrize('case,rounds', CASES)
def test_level1(case, rounds):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_joint_contact import kernel as device

    inputs = _inputs(case, rounds)
    with _testing.simulator_only():
        actual = device.pgs_joint_contact(*inputs)
    _kernel_check(case, rounds, inputs, actual)


@pytest.mark.compiled
@pytest.mark.parametrize('case,rounds', CASES)
def test_level2(case, rounds, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_joint_contact import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    inputs = _inputs(case, rounds)
    kernel, frame = device._prepare(*inputs)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(frame)):
        folder = tmp_path / str(index)
        folder.mkdir()
        outputs, seconds, counts = compile_program(kernel, args, folder)
        assert counts['TENSOR_TENSOR'] > 0
        assert outputs[2].dtype == np.int32 and np.isin(outputs[2], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (frame.nenv + 127) // 128
    actual = device._unpack(batches, frame.nenv, frame.cvel.shape[1], *(mask.shape[1] for mask in inputs[5:8]))
    _kernel_check(case, rounds, inputs, actual)
