"""Independent dense row-space replay of bilateral rigid-body joint blocks.

Run identical dynamic blocks through both NKI execution levels.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_joint_block.reference import pgs_joint_block
from neuron_sim.solver.pgs.pgs_joint_block.reference import pgs_joint_block as reference
from tests.constraint.core.test_efc_jac import compile_program

CASES = [('shared', 1, 1), ('holes', 7, 3), ('rank', 7, 2), ('fixed', 9, 2), ('zero', 5, 0), ('dense', 129, 4)]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _chain(dtype, nenv):
    rng = np.random.default_rng(88)
    velocity = rng.integers(-16, 17, (nenv, 3, 6)).astype(dtype) / 16
    mass = np.full((nenv, 3), 0.5, dtype=dtype)
    inertia = np.tile(np.array([[2, -1, 0.25], [-1, 1.5, 0], [0.25, 0, 1]], dtype=dtype), (nenv, 3, 1, 1))
    pairs = np.tile([[0, 1], [1, 2]], (nenv, 1, 1))
    pairs[1::2] = [[2, 0], [0, 1]]
    axes = np.eye(3, dtype=dtype)
    jac = np.empty((nenv, 2, 3, 2, 6), dtype=dtype)
    for joint, arm in enumerate(([0, 0, 1], [0, 0, -1])):
        jac[:, joint, :, 1, :3] = np.cross(arm, axes)
        jac[:, joint, :, 1, 3:] = axes
    jac[..., 0, :] = -jac[..., 1, :]
    target = rng.integers(-16, 17, (nenv, 2, 3)).astype(dtype) / 16
    active = np.ones_like(target, dtype=bool)
    active[1::4, 0, 1] = False
    active[2::4, 1] = False
    active[3::4] = False
    if dtype == np.float32:
        mass *= rng.uniform(0.7, 1.3, mass.shape).astype(dtype)
        inertia *= rng.uniform(0.7, 1.3, mass.shape + (1, 1)).astype(dtype)
    return velocity, mass, inertia, pairs, jac, target, active


def _dense(velocity, mass, inertia, pairs, jac, target, active, iterations):
    njoint, width = target.shape
    inverse = np.zeros((velocity.size, velocity.size))
    for body, offset in enumerate(range(0, velocity.size, 6)):
        inverse[offset:offset + 3, offset:offset + 3] = inertia[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = mass[body] * np.eye(3)
    rows = np.zeros((njoint, width, velocity.size))
    for joint, pair in enumerate(pairs):
        for side, body in enumerate(pair):
            rows[joint, :, 6 * body:6 * body + 6] = jac[joint, :, side]
    rows[~active] = 0
    rows = rows.reshape(target.size, velocity.size)
    matrix = rows @ inverse @ rows.T
    blocks = matrix.reshape(njoint, width, njoint, width)
    response = np.stack([blocks[index, :, index] for index in range(njoint)])
    rhs = target.ravel() - rows @ velocity.ravel()
    impulse = np.zeros(target.size)
    history = np.zeros((iterations, njoint, width))
    scale = np.zeros_like(history)
    for step in range(iterations):
        for joint in range(njoint):
            selected = np.flatnonzero(active[joint]) + joint * width
            if not selected.size:
                continue
            old = impulse[selected].copy()
            impulse[selected] = 0
            other = matrix[selected] @ impulse
            impulse[selected] = np.linalg.solve(matrix[np.ix_(selected, selected)], rhs[selected] - other)
            history[step, joint, active[joint]] = impulse[selected] - old
            scale[step, joint, active[joint]] = abs(impulse[selected]) + abs(old)
    final = velocity.ravel() + inverse @ rows.T @ impulse
    residual = np.where(active, (matrix @ impulse - rhs).reshape(target.shape), 0)
    residual_scale = (abs(rows) @ abs(final)).reshape(target.shape) + abs(target)
    expected = (response, ~active.any(axis=1), impulse.reshape(target.shape),
                final.reshape(velocity.shape), residual, history)
    return expected, residual_scale, scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_dense_replay(dtype, nenv, iterations, record_property):
    inputs = _chain(dtype, nenv)
    for array in inputs:
        array.flags.writeable = False
    reference = [array.astype(float) if array.dtype.kind == 'f' else array for array in inputs]
    expected, residual_scale, delta_scale = zip(
        *(_dense(*env, iterations) for env in zip(*reference, strict=True)), strict=True
    )
    result = pgs_joint_block(*inputs, iterations)
    for name, actual, values in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        desired = np.stack(values)
        assert actual.shape == desired.shape
        assert actual.dtype == (bool if name == 'no_response' else dtype)
        if dtype == np.float64 or name == 'no_response':
            np.testing.assert_array_equal(actual, desired)
            continue
        scale = abs(desired) + 1
        if name == 'round_delta':
            scale = np.arange(1, iterations + 1)[None, :, None, None] * (np.stack(delta_scale) + 1)
        elif name == 'residual':
            scale = max(1, iterations) * (np.stack(residual_scale) + 1)
        ratio = abs(actual - desired) / (16 * np.finfo(np.float32).eps * scale)
        worst = ratio.max(initial=0)
        record_property(name, float(worst))
        assert worst <= 1
    disabled = ~inputs[-1]
    np.testing.assert_array_equal(result.impulse[disabled], 0)
    np.testing.assert_array_equal(result.residual[disabled], 0)
    np.testing.assert_array_equal(result.response[disabled], 0)
    np.testing.assert_array_equal(result.response.swapaxes(-1, -2)[disabled], 0)
    np.testing.assert_array_equal(result.round_delta.transpose(0, 2, 3, 1)[disabled], 0)
    np.testing.assert_array_equal(result.cvel[3::4], inputs[0][3::4])


def test_coupled_one_visit(dtype):
    velocity, mass, inertia, pairs, jac, target, active = _chain(dtype, 1)
    velocity.fill(0)
    mass.fill(0.5)
    inertia[:] = [[2, -1, 0.25], [-1, 1.5, 0], [0.25, 0, 1]]
    target[0, 0] = [2, -3, 0]
    active[:, 1] = False
    result = pgs_joint_block(velocity, mass, inertia, pairs, jac, target, active, 1)
    np.testing.assert_array_equal(result.response[0, 0], [[4, 2, 0], [2, 5, 0], [0, 0, 1]])
    np.testing.assert_array_equal(result.impulse[0, 0], [1, -1, 0])
    np.testing.assert_array_equal(result.cvel[0, 1], [1, 0.5, 0.25, 0.5, -0.5, 0])
    np.testing.assert_array_equal(result.cvel[0, 0], -result.cvel[0, 1])
    np.testing.assert_array_equal(result.residual, 0)


def test_shared_velocity(dtype):
    velocity, mass, inertia, pairs, jac, target, active = _chain(dtype, 1)
    mass.fill(0.5)
    velocity.fill(0)
    active[..., :2] = False
    target[..., 2] = [2, 3]
    result = pgs_joint_block(velocity, mass, inertia, pairs, jac, target, active, 2)
    np.testing.assert_array_equal(result.round_delta[0, :, :, 2], [[2, 4], [2, 1]])
    np.testing.assert_array_equal(result.impulse[0, :, 2], [4, 5])
    np.testing.assert_array_equal(result.cvel[0, :, 5], [-2, -0.5, 2.5])
    np.testing.assert_array_equal(result.residual[0, :, 2], [-0.5, 0])


def test_rank_loss_and_mask(dtype):
    velocity, mass, inertia, pairs, jac, target, active = _chain(dtype, 4)
    active[:] = True
    active[:, 1] = False
    mass.fill(0.5)
    inertia.fill(0)
    jac[:, 0, 1] = jac[:, 0, 0]
    active[1, 0, 1] = False
    jac[1, 0, 1] = np.nan
    target[1, 0, 1] = np.nan
    mass[2] = 0
    active[3] = False
    with np.errstate(all='raise'):
        result = pgs_joint_block(velocity, mass, inertia, pairs, jac, target, active, 2)
    np.testing.assert_array_equal(result.no_response, [[True, True], [False, True], [True, True], [True, True]])
    np.testing.assert_array_equal(result.cvel[[0, 2, 3]], velocity[[0, 2, 3]])
    np.testing.assert_array_equal(result.impulse[result.no_response], 0)
    np.testing.assert_array_equal(result.round_delta.swapaxes(1, 2)[result.no_response], 0)
    np.testing.assert_array_equal(result.response[2], 0)
    np.testing.assert_array_equal(result.residual, 0)
    np.testing.assert_array_equal(result.impulse[1, 0, 1], 0)
    assert np.any(result.impulse[1, 0] != 0)


def test_moving_fixed_endpoint(dtype):
    velocity, mass, inertia, pairs, jac, target, active = _chain(dtype, 1)
    mass[:] = [0, 1, 0]
    inertia.fill(0)
    target.fill(0)
    jac[..., :3] = 0
    active[:, 1] = False
    result = pgs_joint_block(velocity, mass, inertia, pairs, jac, target, active, 1)
    np.testing.assert_array_equal(result.cvel[:, 0], velocity[:, 0])
    np.testing.assert_array_equal(result.cvel[:, 1, 3:], velocity[:, 0, 3:])
    np.testing.assert_array_equal(result.cvel[..., :3], velocity[..., :3])


def test_singular_neighbor(dtype):
    velocity, mass, inertia, pairs, jac, target, active = _chain(dtype, 1)
    velocity.fill(0)
    mass.fill(0.5)
    inertia.fill(0)
    jac[:, 0, 2] = jac[:, 0, 0] + jac[:, 0, 1]
    target[:] = [[1, 2, 4], [-1, 2, 3]]
    result = pgs_joint_block(velocity, mass, inertia, pairs, jac, target, active, 3)
    np.testing.assert_array_equal(result.no_response, [[True, False]])
    np.testing.assert_array_equal(result.impulse, [[[0, 0, 0], [-1, 2, 3]]])
    np.testing.assert_array_equal(result.cvel[0, :, 3:], [[0, 0, 0], [0.5, -1, -1.5], [-0.5, 1, 1.5]])
    np.testing.assert_array_equal(result.round_delta[:, 1:], 0)


def _inputs(case, nenv):
    velocity, mass, inertia, pairs, jac, target, active = _chain(np.float32, nenv)
    if case == 'shared':
        velocity.fill(0)
        target.fill(0)
        target[:, 0] = [1, -2, 3]
    elif case == 'holes':
        jac[~active] = np.nan
        target[~active] = np.nan
    elif case == 'rank':
        jac[::2, 0, 2] = jac[::2, 0, 0]
        jac[1, 0, 1] = jac[1, 0, 0]
        jac[4, 1, 1] = 0
    elif case == 'fixed':
        mass[:, 0] = 0
        inertia[:, 0] = 0
        mass[::2, 1] = 0
        inertia[::2, 1] = 0
        jac, target, active = jac[:, :, :2], target[:, :, :2], active[:, :, :2]
    elif case == 'dense':
        rng = np.random.default_rng(188)
        jac += rng.uniform(-.12, .12, jac.shape).astype(np.float32)
        pairs[-1] = [[1, 0], [2, 1]]
        target[-1] = [[1, 2, -1], [0, 1, 2]]
    return velocity, mass, inertia, pairs.astype(np.int32), jac, target, active


def _check(case, inputs, expected, actual):
    velocity, mass, inertia, _, _, _, active = inputs
    dead = ~active | expected.no_response[..., None]
    fixed = (mass == 0) & ~(inertia != 0).any(axis=(-1, -2))
    np.testing.assert_array_equal(actual.no_response, expected.no_response)
    np.testing.assert_array_equal(actual.cvel[fixed], velocity[fixed])
    np.testing.assert_array_equal(actual.cvel[dead.all(axis=(1, 2))], velocity[dead.all(axis=(1, 2))])
    np.testing.assert_array_equal(actual.impulse[dead], 0)
    np.testing.assert_array_equal(actual.residual[dead], 0)
    np.testing.assert_array_equal(actual.round_delta.transpose(0, 2, 3, 1)[dead], 0)
    np.testing.assert_array_equal(actual.response[~active], 0)
    np.testing.assert_array_equal(actual.response.swapaxes(-1, -2)[~active], 0)
    if case == 'shared':
        assert np.any(actual.response[0, 0, 0, 1:] != 0)
        assert np.linalg.norm(actual.round_delta[0, 0, 1]) > .1
    if case == 'rank':
        assert actual.no_response[0, 0] and not actual.no_response[1, 0]
        assert actual.response[0, 0, 2, 2] > 0
    for name in expected._fields:
        if name == 'no_response':
            continue
        result, ref = getattr(actual, name), getattr(expected, name)
        assert result.dtype == np.float32
        assert np.isfinite(result).all()
        bound = 16 * np.finfo(np.float32).eps * (abs(ref.astype(np.float64)) + 1)
        ratio = abs(result.astype(np.float64) - ref) / bound
        worst = ratio.max(initial=0)
        assert worst <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,iterations', CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_joint_block(case, nenv, iterations, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_joint_block import kernel as pgs_joint_block

    inputs = _inputs(case, nenv)
    expected = reference(*inputs, iterations)
    _, njoint, width = inputs[-1].shape
    kernel = pgs_joint_block.build(nbody=inputs[0].shape[1], njoint=njoint, width=width, iterations=iterations)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=True)))
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(index)
            folder.mkdir()
            outputs, seconds, counts = compile_program(kernel, args, folder)
            assert counts['TENSOR_TENSOR'] > 0
        assert len(outputs) == len(kernel.output_names)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    fields = [np.concatenate(parts)[:nenv].reshape(ref.shape)
              for parts, ref in zip(zip(*batches, strict=True), expected[:len(kernel.output_names)], strict=True)]
    if not iterations:
        fields.append(np.empty((nenv, 0, njoint, width), np.float32))
    _check(case, inputs, expected, type(expected)(*fields))
