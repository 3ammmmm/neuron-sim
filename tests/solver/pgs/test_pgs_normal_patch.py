"""Independent point-velocity probes and dense active-face minimization.

Dynamic normal patches: identical frame and accuracy checks at both levels.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_normal_patch.reference import pgs_normal_patch
from neuron_sim.solver.pgs.pgs_normal_patch.reference import pgs_normal_patch as reference

CASES = [
    ('switch', 1, 1, 2, 1, 1), ('switch', 129, 1, 2, 1, 1), ('negative', 7, 1, 3, 1, 1),
    ('chain', 1, 3, 1, 0, 1), ('chain', 7, 3, 1, 1, 1), ('chain', 129, 3, 1, 4, 2),
    ('release', 7, 2, 1, 1, 1), ('release', 129, 2, 1, 2, 2), ('holes', 129, 1, 3, 2, 1),
    ('fixed', 7, 2, 2, 2, 1), ('empty', 1, 0, 3, 2, 1), ('empty', 7, 2, 0, 1, 1),
    ('dense', 7, 1, 3, 1, 1), ('dense', 129, 2, 2, 2, 2), ('dense', 129, 2, 2, 3, 1),
    ('same_body', 7, 1, 2, 1, 1), ('mixed', 129, 2, 2, 2, 1), ('full', 1, 1, 3, 1, 1),
]


def _scene(dtype, nenv=1, patches=1, width=2):
    shape = nenv, patches, width
    body_id = np.broadcast_to([0, 1], (*shape, 2)).copy()
    normal = np.zeros((*shape, 3), dtype)
    normal[..., 2] = 1
    arm = np.zeros((*shape, 2, 3), dtype)
    valid = np.ones(shape, bool)
    cvel = np.zeros((nenv, 3, 6), dtype)
    mass = np.broadcast_to(np.array([0, 1, 1], dtype), (nenv, 3)).copy()
    inertia = mass[..., None, None] * np.eye(3, dtype=dtype)
    return body_id, normal, arm, valid, cvel, mass, inertia


def _reference(body_id, normal, arm, valid, cvel, mass, inertia, iterations):
    normal, arm, cvel, mass, inertia = (array.astype(float) for array in (normal, arm, cvel, mass, inertia))
    changes = np.zeros((valid.size, *cvel.shape))
    for slot in np.flatnonzero(valid):
        index = np.unravel_index(slot, valid.shape)
        for side, body in enumerate(body_id[index]):
            force = (2 * side - 1) * normal[index]
            changes[slot, body, :3] += inertia[body] @ np.cross(arm[index][side], force)
            changes[slot, body, 3:] += mass[body] * force

    probes = np.concatenate((cvel[None], changes))
    speeds = np.zeros((valid.size, len(probes)))
    for slot in np.flatnonzero(valid):
        index = np.unravel_index(slot, valid.shape)
        velocities = probes[:, body_id[index]]
        points = velocities[..., 3:] + np.cross(velocities[..., :3], arm[index])
        speeds[slot] = (points[:, 1] - points[:, 0]) @ normal[index]
    free, matrix = speeds[:, 0], speeds[:, 1:]
    live = valid.ravel() & (matrix.diagonal() > 0)
    impulse = np.zeros(valid.size)
    for _ in range(iterations):
        for rows in np.arange(valid.size).reshape(valid.shape):
            rows = rows[live[rows]]
            impulse[rows] = 0
            bias = free + matrix @ impulse
            best = 0.0
            for bits in range(1, 1 << len(rows)):
                face = rows[(bits >> np.arange(len(rows))) % 2 == 1]
                principal = matrix[np.ix_(face, face)]
                if np.linalg.matrix_rank(principal) < len(face):
                    continue
                trial = np.linalg.solve(principal, -bias[face])
                cost = trial @ (0.5 * principal @ trial + bias[face])
                if np.all(trial > 0) and cost < best:
                    best = cost
                    impulse[rows] = 0
                    impulse[face] = trial
    velocity = cvel + np.einsum('r,rbi->bi', impulse, changes)
    residual = np.where(live, free + matrix @ impulse, 0)
    scale = np.abs(free) + np.abs(matrix) @ impulse
    return impulse.reshape(valid.shape), velocity, residual.reshape(valid.shape), scale.reshape(valid.shape)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_dense_faces(dtype, nenv, iterations):
    args = _scene(dtype, nenv, 3, 3)
    body_id, normal, arm, valid, cvel, mass, inertia = args
    rng = np.random.default_rng(540)
    body_id[:, 1] = [1, 2]
    body_id[:, 2] = [2, 0]
    normal[:] = np.linalg.qr(rng.normal(size=normal.shape))[0]
    arm[:] = rng.uniform(-0.4, 0.4, arm.shape)
    valid[:] = rng.random(valid.shape) > 0.2
    valid[0] = True
    cvel[:] = rng.uniform(-1, 1, cvel.shape)
    mass[:, 1:] = rng.uniform(0.75, 1.5, mass[:, 1:].shape)
    axes = rng.uniform(-0.5, 0.5, inertia[:, 1:].shape)
    inertia[:, 1:] += axes @ axes.swapaxes(-1, -2)
    snapshots = [array.copy() for array in args]
    expected = [_reference(*sample, iterations) for sample in zip(*args, strict=True)]
    force, speed, raw, scale = map(np.stack, zip(*expected, strict=True))
    impulse, velocity, active, residual = pgs_normal_patch(*args, iterations)
    for original, array in zip(snapshots, args, strict=True):
        np.testing.assert_array_equal(original, array)
    assert active.dtype == bool
    np.testing.assert_array_equal(active, force > 0)
    np.testing.assert_array_equal(velocity[:, 0], cvel[:, 0])
    np.testing.assert_array_equal(impulse[~active], 0)
    np.testing.assert_array_equal(residual[~valid], 0)
    ratios = []
    for actual, want, magnitude, rounds in ((impulse, force, force, 1), (velocity, speed, abs(speed), 1),
                                                  (residual, raw, scale, max(1, iterations))):
        assert actual.dtype == dtype and actual.shape == want.shape
        bound = 16 * np.finfo(dtype).eps * rounds * (1 + magnitude)
        ratios.append(float(np.max(abs(actual - want) / bound)))
    assert np.all(np.array(ratios) <= 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('spin', 'expected', 'exit_speed'), [
    (2, [1, 2], [0, 0]), (5, [0, 4], [1, 0]), (-1, [3, 0], [0, 1]),
])
def test_cross_term_and_lift_off(dtype, spin, expected, exit_speed):
    args = _scene(dtype)
    args[2][0, 0, 1, 1, 0] = 1
    args[4][0, 1, [1, 5]] = [spin, -3]
    impulse, velocity, active, residual = pgs_normal_patch(*args, 1)
    np.testing.assert_array_equal(impulse[0, 0], expected)
    np.testing.assert_array_equal(active[0, 0], np.array(expected) > 0)
    np.testing.assert_array_equal(velocity[0, 1, [1, 5]], [spin - expected[1], sum(expected) - 3])
    np.testing.assert_array_equal(residual[0, 0], exit_speed)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_coupling_activates_separating_row(dtype):
    args = _scene(dtype, width=3)
    args[2][0, 0, :, 1] = [[1, 0, 0], [1, 0, 0], [-1, 1, 0]]
    args[4][0, 1, [0, 1, 5]] = [-3, -6, -4]
    args[6][0, 1, 1, 1] = 3
    impulse, velocity, active, residual = pgs_normal_patch(*args, 1)
    np.testing.assert_array_equal(impulse.ravel(), [1, 0, 3])
    np.testing.assert_array_equal(active.ravel(), [True, False, True])
    np.testing.assert_array_equal(velocity, 0)
    np.testing.assert_array_equal(residual, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_later_patch_releases_previous_load(dtype):
    args = _scene(dtype, patches=2, width=1)
    args[0][:, 1] = [2, 1]
    args[4][0, :, 5] = [0, -1, 3]
    args[5][:, 2] = 0
    args[6][:, 2] = 0
    for rounds, loads in enumerate(([1, 3], [0, 4]), start=1):
        impulse, velocity, active, residual = pgs_normal_patch(*args, rounds)
        np.testing.assert_array_equal(impulse.ravel(), loads)
        np.testing.assert_array_equal(active.ravel(), np.array(loads) > 0)
        np.testing.assert_array_equal(velocity[0, :, 5], [0, 3, 3])
        np.testing.assert_array_equal(residual.ravel(), [3, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [0, 1, 2, 4])
def test_chain_exit_not_local_residual(dtype, rounds):
    args = _scene(dtype, patches=3, width=1)
    args[0][:, 2] = [1, 2]
    args[3][:, 1] = False
    args[4][0, :, 5] = [0, -2, -4]
    impulse, velocity, active, residual = pgs_normal_patch(*args, rounds)
    load = 4 * (1 - 0.5 ** rounds)
    np.testing.assert_array_equal(impulse.ravel(), [2 * load - 2 if rounds else 0, 0, load])
    np.testing.assert_array_equal(active.ravel(), [rounds > 0, False, rounds > 0])
    np.testing.assert_array_equal(velocity[0, :, 5], [0, load - 4 if rounds else -2, load - 4])
    np.testing.assert_array_equal(residual.ravel(), [load - 4 if rounds else -2, 0, 0 if rounds else -2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_duplicate_with_hole_and_fixed_pair(dtype):
    args = _scene(dtype, width=5)
    body_id, normal, arm, valid, cvel, mass, inertia = args
    valid[..., 0] = False
    body_id[..., 0, :] = 99
    normal[..., 0, :] = np.nan
    arm[..., 0, :, :] = np.nan
    mass[:, 2] = 0
    inertia[:, 2] = 0
    body_id[..., 2, :] = [0, 2]
    cvel[0, :, 5] = [2, -1, -5]
    impulse, velocity, active, residual = pgs_normal_patch(*args, 3)
    np.testing.assert_array_equal(impulse.ravel(), [0, 3, 0, 0, 0])
    np.testing.assert_array_equal(active, impulse > 0)
    np.testing.assert_array_equal(velocity[0, :, 5], [2, 2, -5])
    np.testing.assert_array_equal(residual, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('patches', 'width'), [(0, 3), (2, 0), (2, 4)])
def test_empty_or_unresponsive(dtype, patches, width):
    args = _scene(dtype, 7, patches, width)
    args[4][:, 1, 5] = -1
    args[5][:] = 0
    args[6][:] = 0
    impulse, velocity, active, residual = pgs_normal_patch(*args, 2)
    assert impulse.shape == active.shape == residual.shape == args[3].shape
    np.testing.assert_array_equal(velocity, args[4])
    for result in (impulse, active, residual):
        np.testing.assert_array_equal(result, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_budget(dtype):
    with pytest.raises(ValueError, match='iterations'):
        pgs_normal_patch(*_scene(dtype), -1)


def _frame(case, nenv, patches, width):
    args = _scene(np.float32, nenv, patches, width)
    ids, normal, arm, valid, cvel, mass, inertia = args
    cvel[:, 0, 0] = -0.
    cvel[:, 1, 5] = -3
    if case == 'switch':
        arm[:, 0, 1, 1, 0] = 1
        cvel[:, 1, 1] = 2
        cvel[:-1, 1, 1] = np.linspace(-1, 5, nenv - 1)
    elif case == 'full':
        arm[:, 0, :, 1] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        cvel[:, 1, [0, 1, 5]] = [-3, 2, -6]
    elif case == 'negative':
        arm[:, 0, :, 1] = [[1, 0, 0], [1, 0, 0], [-1, 1, 0]]
        cvel[:, 1, [0, 1, 5]] = [-3, -6, -4]
        inertia[:, 1, 1, 1] = 3
    elif case == 'chain':
        ids[:, 2] = [1, 2]
        valid[:, 1] = False
        cvel[:, :, 5] = [0, -2, -4]
    elif case == 'release':
        ids[:, 1] = [2, 1]
        cvel[:, :, 5] = [0, -1, 3]
        mass[:, 2] = inertia[:, 2] = 0
    elif case == 'holes':
        valid[:, 0, 0] = False
        ids[:, 0, 0] = 99
        normal[:, 0, 0] = arm[:, 0, 0] = np.nan
        cvel[:, 0, 5] = 2
        valid[1::3] = False
        ids[2::3, 0, 1] = [0, 2]
        mass[:, 2] = inertia[:, 2] = 0
    elif case == 'fixed':
        mass[:] = inertia[:] = 0
        cvel[:, 0, 5] = 2
    elif case == 'same_body':
        ids[:] = [1, 1]
        arm[:, 0, 1, 1, 0] = 1
        cvel[:, 1, 1] = 2
    elif case in ('dense', 'mixed'):
        rng = np.random.default_rng(154)
        normal[:] = np.linalg.qr(rng.normal(size=(*valid.shape[:2], 3, 3)))[0][:, :, :width]
        arm[:] = rng.uniform(-.4, .4, arm.shape)
        cvel[:] = rng.uniform(-1, 1, cvel.shape)
        mass[:, 1:] = rng.uniform(.75, 1.5, (nenv, 2))
        axes = rng.uniform(-.5, .5, inertia[:, 1:].shape)
        inertia[:, 1:] += axes @ axes.swapaxes(-1, -2)
        if patches > 1:
            ids[:, 1] = [1, 2]
        if case == 'mixed':
            ids[::2, 0, 1] = [2, 1]
            ids[1::3, 1, 0] = [2, 0]
            valid[:] = rng.random(valid.shape) > .2
    else:
        assert case == 'empty'
    return args


def _scale(args, impulse):
    ids, normal, arm, valid, cvel, mass, inertia = args
    jac = np.zeros((*valid.shape, *cvel.shape[1:]), np.float32)
    slots = np.nonzero(valid)
    for side, sign in enumerate((-1, 1)):
        linear = sign * normal[slots]
        jac[(*slots, ids[slots][:, side])] += np.c_[np.cross(arm[slots][:, side], linear), linear]
    jac = jac.reshape(len(cvel), valid.shape[1] * valid.shape[2], *cvel.shape[1:])
    response = np.empty_like(jac)
    response[..., :3] = np.einsum('ebij,erbj->erbi', inertia, jac[..., :3])
    response[..., 3:] = mass[:, None, :, None] * jac[..., 3:]
    matrix = np.einsum('erbi,esbi->ers', jac, response)
    free = np.einsum('erbi,ebi->er', jac, cvel)
    scale = abs(free) + np.einsum('ers,es->er', abs(matrix), impulse.reshape(free.shape))
    return scale.reshape(valid.shape), matrix.diagonal(axis1=1, axis2=2).reshape(valid.shape) <= 0


def _check(args, steps, outputs):
    expected = reference(*args, steps)
    impulse, velocity, active, residual = outputs
    np.testing.assert_array_equal(active, expected[2], err_msg='active')
    np.testing.assert_array_equal(active, impulse > 0)
    fixed = (args[5] == 0) & ~args[6].any(axis=(-1, -2))
    np.testing.assert_array_equal(velocity[fixed].view(np.uint32), args[4][fixed].view(np.uint32))
    scale, dead = _scale(args, expected[0])
    for array in (impulse, residual):
        np.testing.assert_array_equal(array[dead].view(np.uint32), 0)
    for index, magnitude, rounds in ((0, abs(expected[0]), 1), (1, abs(expected[1]), 1), (3, scale, max(1, steps))):
        target = expected[index].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + magnitude.astype(np.float64))
        ratio = abs(outputs[index] - target) / bound
        worst = int(np.unravel_index(ratio.argmax(), ratio.shape)[0]) if ratio.size else None
        assert ratio.max(initial=0) <= 1, (index, worst)


def exercise(case, nenv, patches, width, steps, group, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_normal_patch import kernel as pgs_normal_patch

    kernel = pgs_normal_patch.build(bodies=3, patches=patches, width=width, iterations=steps, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    args = _frame(case, nenv, patches, width)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, args, strict=True)))
    for frame in range(2 if case == 'switch' else 1):
        if frame:
            data.arm[-1, 0, 0, 1, 0] = -.5
            data.cvel[-1, 1, 1] = 5
        batches = []
        for batch, inputs in enumerate(kernel.batches(data)):
            result = launch(kernel, inputs, frame, batch)
            if not patches * width:
                assert result.shape == (128, group, 1, 18)
                empty = np.empty((128, group, 0, 1), np.float32)
                result = (empty, result, empty.astype(np.int32), empty)
            for array, cols, dtype in zip(result, (1, 18, 1, 1), (np.float32, np.float32, np.int32, np.float32),
                                          strict=True):
                assert array.dtype == dtype and array.shape == (128, group, 1 if cols == 18 else patches * width, cols)
            batches.append(result)
        assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
        rows = (patches, width)
        shapes = (rows, (3, 6), rows, rows)
        outputs = tuple(np.concatenate(parts).reshape(len(batches) * 128 * group, *shape)[:nenv]
                        for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True))
        _check(args, steps, outputs)
        if case == 'switch':
            if not frame:
                first = outputs
                np.testing.assert_array_equal(first[0][-1, 0], [1, 2])
            else:
                for before, after in zip(first, outputs, strict=True):
                    np.testing.assert_array_equal(before[:-1], after[:-1])
                np.testing.assert_array_equal(outputs[2][-1, 0], [0, 1])
        if case == 'negative':
            np.testing.assert_array_equal(outputs[2][0, 0], [1, 0, 1])
        if case == 'full':
            np.testing.assert_array_equal(outputs[0][0, 0], [1, 2, 3])
        if case == 'release':
            np.testing.assert_array_equal(outputs[0][0, :, 0], [1, 3] if steps == 1 else [0, 4])


def _launch(kernel, inputs, frame, batch):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,patches,width,steps,group', CASES)
def test_patch(case, nenv, patches, width, steps, group):
    exercise(case, nenv, patches, width, steps, group, _launch)


@pytest.mark.simulator
def test_reject_missing_angular_response(monkeypatch):
    from neuron_sim.solver.pgs.pgs_normal_patch import kernel as pgs_normal_patch

    def omit_spin(cx, matrix, vector):
        return cx.binary('fill', vector, 0.)

    monkeypatch.setattr(pgs_normal_patch._math, 'emit_mat_vec', omit_spin)
    with pytest.raises(AssertionError, match='active'):
        exercise(*CASES[0], _launch)
