"""Dense contact-space replay and hand-solvable patch friction cases.

Exercise the same patch frames through NKI and lowered trn2 instructions.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_patch.reference import pgs_patch
from neuron_sim.solver.pgs.pgs_patch.reference import pgs_patch as reference
from tests.constraint.core.test_efc_jac import compile_program

CASES = [
    ('joint', 1), ('shared', 1), ('ordered', 1), ('ordered', 2), ('exclude', 3),
    ('no_load', 2), ('no_slip', 2), ('zero_mu', 2), ('empty', 1), ('no_patch', 1),
    ('revoke', 2), ('dense', 0), ('dense', 1), ('dense', 5), ('tail', 2), ('group', 3), ('both_empty', 1),
]


def _dense(cvel, jac, response, valid, patch_id, normal, friction, iterations):
    rows = jac.astype(np.float64).reshape(-1, cvel.size)
    columns = response.astype(np.float64).reshape(-1, cvel.size).T
    matrix = rows @ columns
    bias = rows @ cvel.ravel()
    diagonal = matrix.diagonal()
    active = valid & np.all(diagonal.reshape(-1, 2) > 0, axis=1)
    force = np.zeros(len(rows))
    used = np.zeros(len(friction))
    for _ in range(iterations):
        for patch, coefficient in enumerate(friction):
            contacts = np.flatnonzero(active & (patch_id == patch))
            indices = (2 * contacts[:, None] + [0, 1]).ravel()
            radius = float(coefficient) * sum(max(float(normal[index]), 0) for index in contacts)
            residual = bias[indices] + matrix[indices] @ force
            trial = force[indices] - residual / diagonal[indices]
            length = np.linalg.norm(trial)
            force[indices] = trial if length <= radius else radius * trial / length
            used[patch] = min(length, radius)
    return force.reshape(-1, 2), used, cvel + (columns @ force).reshape(cvel.shape)


def _batch(dtype, nenv):
    rng = np.random.default_rng(350)
    cvel = rng.uniform(-1, 1, (nenv, 4, 6)).astype(dtype)
    jac = np.zeros((nenv, 5, 2, 4, 6), dtype=dtype)
    for slot, pair in enumerate([(0, 1), (1, 2), (2, 3), (0, 3), (1, 3)]):
        axes = np.roll(np.eye(3)[:2], slot, axis=1)
        for side, body in enumerate(pair):
            arm = rng.uniform(-0.5, 0.5, (nenv, 1, 3))
            linear = (2 * side - 1) * axes
            jac[:, slot, :, body, :3] = np.cross(arm, linear)
            jac[:, slot, :, body, 3:] = linear
    inverse = rng.uniform(0.5, 1.5, cvel.shape).astype(dtype)
    inverse[:, 0] = 0
    response = jac * inverse[:, None, None]
    valid = rng.random((nenv, 5)) > 0.15
    valid[0] = True
    patch_id = rng.integers(0, 3, valid.shape)
    patch_id[0] = [1, 0, 1, 2, 0]
    normal = rng.uniform(0, 1, valid.shape).astype(dtype)
    friction = rng.uniform(0.1, 0.8, (nenv, 3)).astype(dtype)
    return cvel, jac, response, valid, patch_id, normal, friction


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_dense_projection(dtype, nenv, iterations):
    args = _batch(dtype, nenv)
    expected = [_dense(*sample, iterations) for sample in zip(*args, strict=True)]
    result = pgs_patch(*args, iterations)
    np.testing.assert_array_equal(result[2][:, 0], args[0][:, 0])
    np.testing.assert_array_equal(result[0][~args[3]], 0)
    ratios = []
    for actual, samples in zip(result, zip(*expected, strict=True), strict=True):
        reference = np.stack(samples)
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratios.append(float(np.max(np.abs(actual - reference) / bound)))
    assert np.all(np.array(ratios) <= 1)


def _points(dtype, count):
    cvel = np.zeros((1, count, 6), dtype=dtype)
    jac = np.zeros((1, count, 2, count, 6), dtype=dtype)
    for slot in range(count):
        jac[0, slot, :, slot, 3:5] = np.eye(2)
    return (cvel, jac, jac.copy(), np.ones((1, count), bool), np.zeros((1, count), int),
            np.ones((1, count), dtype), np.ones((1, 1), dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_joint_not_pointwise(dtype):
    args = _points(dtype, 2)
    args[0][0, 0, 3] = -3
    args[0][0, 1, 4] = -4
    args[5][:] = [0.5, 2]
    impulse, used, velocity = pgs_patch(*args, 1)
    np.testing.assert_array_equal(impulse, [[[1.5, 0], [0, 2]]])
    np.testing.assert_array_equal(used, [[2.5]])
    np.testing.assert_array_equal(velocity[0, :, 3:5], [[-1.5, 0], [0, -2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_simultaneous_shared_body(dtype):
    args = _points(dtype, 2)
    args[0][0, 0, 3] = -2
    for rows in args[1:3]:
        rows[:, 1] = rows[:, 0]
    args[6][:] = 3
    impulse, used, velocity = pgs_patch(*args, 1)
    np.testing.assert_array_equal(impulse, [[[2, 0], [2, 0]]])
    np.testing.assert_array_equal(used, np.sqrt(np.array([[8]], dtype)))
    assert velocity[0, 0, 3] == 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('rounds', 'forces', 'speeds'), [(1, [1, -3], [1, 1]), (2, [0, -3.5], [0.5, 0.5])])
def test_order_and_release(dtype, rounds, forces, speeds):
    cvel, jac, response, valid, ids, normal, _ = _points(dtype, 2)
    cvel[0, :, 3] = [-3, 4]
    ids[:] = [1, 0]
    for rows in (jac, response):
        rows[:] = rows[:, ::-1].copy()
        rows[:, 0] -= rows[:, 1]
    impulse, used, velocity = pgs_patch(cvel, jac, response, valid, ids, normal, np.array([[1, 5]], dtype), rounds)
    np.testing.assert_array_equal(impulse[0, ::-1, 0], forces)
    np.testing.assert_array_equal(used[0], np.abs(forces))
    np.testing.assert_array_equal(velocity[0, :, 3], speeds)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_local_exclusion(dtype):
    cvel, jac, response, valid, ids, normal, friction = _points(dtype, 5)
    cvel[..., 3] = -4
    valid[0, 1] = False
    ids[0, 2:4] = [-1, 1]
    jac[:, 1:4] = response[:, 1:4] = np.nan
    normal[:, 1:4] = np.nan
    response[0, 4, 1] = 0
    impulse, used, velocity = pgs_patch(cvel, jac, response, valid, ids, normal, friction, 3)
    np.testing.assert_array_equal(impulse[0, 0], [1, 0])
    np.testing.assert_array_equal(impulse[0, 1:], 0)
    np.testing.assert_array_equal(used, [[1]])
    np.testing.assert_array_equal(velocity[0, :, 3], [-3, -4, -4, -4, -4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['empty', 'inactive', 'zero_mu', 'no_load', 'no_slip'])
def test_no_change(dtype, mode):
    args = _points(dtype, 2)
    if mode != 'no_slip':
        args[0][..., 3] = 3
    if mode == 'empty':
        args = (args[0], *(field[:, :0] for field in args[1:6]), args[6])
    elif mode == 'inactive':
        args[3][:] = False
    elif mode == 'zero_mu':
        args[6][:] = 0
    elif mode == 'no_load':
        args[5][:] = [-1, 0]
    initial = args[0].copy()
    impulse, used, velocity = pgs_patch(*args, 3)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(used, [[0]])
    np.testing.assert_array_equal(velocity, initial)


def _frames(case):
    if case in ('dense', 'tail', 'group'):
        args = _batch(np.float32, 7 if case == 'dense' else 129)
        yield args
        if case == 'tail':
            args[3][-1] = False
            yield args
        return
    velocity, jac, response, valid, ids, normal, friction = _points(np.float32, 6 if case == 'exclude' else 2)
    velocity[..., 3] = -3
    if case == 'joint':
        velocity[0, 1, 3:5] = [0, -4]
        normal[:] = [.5, 2]
    elif case == 'shared':
        jac[:, 1] = response[:, 1] = jac[:, 0]
        friction[:] = 4
    elif case == 'ordered':
        ids[:] = [1, 0]
        velocity[0, 1, 3] = 4
        for rows in (jac, response):
            rows[:] = rows[:, ::-1].copy()
            rows[:, 0] -= rows[:, 1]
        friction = np.array([[1, 5]], np.float32)
    elif case == 'exclude':
        valid[0, 1] = False
        ids[0, 2:4] = [-1, 1]
        normal[:, 1:4] = jac[:, 1:4] = response[:, 1:4] = np.nan
        response[:, 4, 1] = 0
        response[:, 5, 0] *= -1
    elif case == 'no_load':
        normal[:] = [-4, 0]
    elif case == 'no_slip':
        velocity[:] = 0
    elif case == 'zero_mu':
        friction[:] = 0
    elif case in ('empty', 'both_empty'):
        jac, response, valid, ids, normal = (array[:, :0] for array in (jac, response, valid, ids, normal))
        if case == 'both_empty':
            friction = friction[:, :0]
    elif case == 'no_patch':
        friction = friction[:, :0]
    elif case == 'revoke':
        friction = np.array([[1, .25]], np.float32)
        normal[:] = [-1, 2]
    args = velocity, jac, response, valid, ids, normal, friction
    yield args
    if case == 'revoke':
        valid[0, 0] = False
        ids[0, 1] = 1
        yield args
        normal[:] = 0
        yield args


def _ratio(result, target):
    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target))
    return float(np.max(np.abs(result - target) / bound, initial=0))


def _check(actual, args, steps):
    from neuron_sim.solver.pgs.pgs_patch import kernel as pgs_patch

    expected = reference(*args, steps)
    ratios = []
    for name, result, target in zip(pgs_patch.BINDING.writes, actual, expected, strict=True):
        assert result.dtype == np.float32 and result.shape == target.shape
        ratio = _ratio(result, target)
        assert ratio <= 1, f'{name} error/bound: {ratio}'
        ratios.append(ratio)
    excluded = np.all(expected[0] == 0, axis=-1)
    np.testing.assert_array_equal(actual[0][excluded], 0)
    np.testing.assert_array_equal(actual[1][expected[1] == 0], 0)
    fixed = np.all(args[2] == 0, axis=(1, 2))
    np.testing.assert_array_equal(actual[2][fixed], args[0][fixed])
    if not expected[0].any():
        np.testing.assert_array_equal(actual[2], args[0])


def _exercise(case, steps, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_patch import kernel as pgs_patch

    previous = None
    for frame, args in enumerate(_frames(case)):
        nenv, bodies, _ = args[0].shape
        slots, patches = args[3].shape[1], args[6].shape[1]
        if frame == 0:
            kernel = pgs_patch.build(G=2 if case == 'group' else 1, nbody=bodies, nslot=slots,
                                     npatch=patches, iterations=steps)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, args, strict=True)))
        batches = []
        for index, batch in enumerate(kernel.batches(data)):
            if folder is None:
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*batch)
            else:
                path = folder / f'{frame}-{index}'
                path.mkdir()
                outputs, seconds, counts = compile_program(kernel, batch, path)
                assert counts and (not slots or not patches or not steps or counts['TENSOR_REDUCE'] > 0)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            physical = dict(zip(kernel.output_names or kernel.writes, outputs, strict=True))
            for name, shape in zip(kernel.writes, ((slots, 2), (patches, 1), (1, 6 * bodies)), strict=True):
                if 0 not in shape:
                    assert physical[name].shape == (128, kernel.G, *shape)
            batches.append(physical)
        assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        actual = []
        for name, shape in zip(kernel.writes, ((slots, 2), (patches,), (bodies, 6)), strict=True):
            if 0 in shape:
                assert name not in batches[0]
                actual.append(np.empty((nenv, *shape), np.float32))
            else:
                actual.append(np.concatenate([batch[name] for batch in batches]).reshape(-1, *shape)[:nenv])
        _check(actual, args, steps)
        if case == 'joint':
            assert _ratio(actual[0][0], np.array([[1.5, 0], [0, 2]], np.float32)) <= 1
        if case == 'shared':
            np.testing.assert_array_equal(actual[0][0, :, 0], [3, 3])
            assert actual[2][0, 0, 3] == 3
        if case == 'ordered':
            forces = np.array([-3, 1] if steps == 1 else [-3.5, 0], np.float32)
            assert _ratio(actual[0][0, :, 0], forces) <= 1
        if case == 'tail' and frame:
            for before, after in zip(previous, actual, strict=True):
                np.testing.assert_array_equal(before[:-1], after[:-1])
            assert previous[0][-1].any() and not actual[0][-1].any()
        if case == 'revoke':
            assert np.count_nonzero(actual[0]) == 2 - frame
        previous = actual


@pytest.mark.simulator
@pytest.mark.parametrize('case,steps', CASES)
def test_nki(case, steps):
    _exercise(case, steps)


@pytest.mark.compiled
@pytest.mark.parametrize('case,steps', CASES)
def test_trn2(tmp_path, case, steps):
    _exercise(case, steps, tmp_path)


@pytest.mark.simulator
def test_nki_detect_missing_contact(monkeypatch):
    from neuron_sim.solver.pgs.pgs_patch import kernel as pgs_patch

    accumulate = pgs_patch._sum_slots

    def omit_last(cx, values):
        return accumulate(cx, values.rows(0, values.shape[0] - 1))

    monkeypatch.setattr(pgs_patch, '_sum_slots', omit_last)
    with pytest.raises(AssertionError, match='impulse error/bound'):
        _exercise('joint', 1)
