"""Independent small-matrix checks for patch history transfer.

Exercise the same resident transfer graph with changing patch ownership and geometry.
"""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_patch_transfer.reference import pgs_patch_transfer
from neuron_sim.solver.pgs.pgs_patch_transfer.reference import pgs_patch_transfer as reference
from tests.constraint.core.test_efc_jac import compile_program

LIMIT = 16 * float(np.finfo(np.float32).eps)


def _case(dtype, old, new, count=1):
    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype), (count, *shape)).copy()

    center = batch([2, -1, 0.5], 3)
    pair = np.tile([1, 2], (count, 1))
    data = dict(pair=pair, center=center, old_impulse=batch([1, 0, 0], old, 3),
                friction=batch(0, new), xipos=batch([[0, 0, 0], [1, 2, 3], [-1, 0, 2]], 3, 3),
                cvel=batch(0, 3, 6), inv_mass=batch([0, 0.5, 2], 3),
                inv_inertia=batch([[1, .25, 0], [.25, 2, .5], [0, .5, 1]], 3, 3, 3))
    for name, size in [('old', old), ('new', new)]:
        data[name + '_valid'] = np.ones((count, size), bool)
        data[name + '_body_id'] = np.tile(pair[:, None], (1, size, 1))
        data[name + '_pos'] = np.tile(center[:, None], (1, size, 1))
        data[name + '_frame'] = batch(np.eye(3)[[2, 0, 1]], size, 3, 3)
    return data


def _faces(matrix, target):
    best = np.zeros(matrix.shape[1])
    score = target @ target
    for size in range(1, len(best) + 1):
        for subset in combinations(range(len(best)), size):
            trial, _, rank, _ = np.linalg.lstsq(matrix[:, subset], target, rcond=None)
            if rank != size or min(trial) <= 0:
                continue
            error = target - matrix[:, subset] @ trial
            if error @ error < score:
                score = error @ error
                best.fill(0)
                best[list(subset)] = trial
    return best


def _blocks(data, name):
    blocks = np.zeros((len(data[name + '_valid']), 6, 3))
    for slot in np.flatnonzero(data[name + '_valid']):
        ids = data[name + '_body_id'][slot]
        if set(ids) != set(data['pair']):
            continue
        dx, dy, dz = data[name + '_pos'][slot] - data['center']
        transform = np.vstack((np.eye(3), [[0, -dz, dy], [dz, 0, -dx], [-dy, dx, 0]]))
        sign = 1 if ids[1] == data['pair'][1] else -1
        blocks[slot] = sign * transform @ data[name + '_frame'][slot].T
    return blocks


def _reference(data, iterations):
    old = _blocks(data, 'old')
    target = sum((block @ value for block, value in zip(old, data['old_impulse'], strict=True)
                  if block.any()), start=np.zeros(6))
    blocks = _blocks(data, 'new')
    dense = blocks.transpose(1, 0, 2).reshape(6, -1)
    impulse = np.zeros((len(blocks), 3))
    for _ in range(iterations):
        for slot, block in enumerate(blocks):
            if not block.any():
                continue
            gradient = block.T @ (dense @ impulse.ravel() - target)
            trial = impulse[slot] - gradient / np.linalg.norm(block, ord=2)**2
            radius = np.linalg.norm(trial[1:])
            direction = trial[1:] / radius if radius else np.array([1., 0.])
            mu = data['friction'][slot]
            rays = np.array([[1, 1], [mu, -mu]])
            normal, tangent = rays @ _faces(rays, np.array([trial[0], radius]))
            impulse[slot] = np.r_[normal, tangent * direction]
    velocity = data['cvel'].copy()
    for slot in np.flatnonzero(impulse.any(axis=1)):
        force = data['new_frame'][slot].T @ impulse[slot]
        for body, signed in zip(data['new_body_id'][slot], (-force, force), strict=True):
            arm = data['new_pos'][slot] - data['xipos'][body]
            velocity[body, :3] += data['inv_inertia'][body] @ np.cross(arm, signed)
            velocity[body, 3:] += data['inv_mass'][body] * signed
    achieved = dense @ impulse.ravel()
    return impulse, achieved, target - achieved, velocity


def _check(data, iterations):
    dtype = data['cvel'].dtype
    original = {key: value.copy() for key, value in data.items()}
    result = pgs_patch_transfer(**data, iterations=iterations)
    for key, value in data.items():
        np.testing.assert_array_equal(value, original[key])
    expected = []
    for env in range(len(data['pair'])):
        single = {key: value[env].astype(float) if value.dtype.kind == 'f' else value[env]
                  for key, value in data.items()}
        expected.append(_reference(single, iterations))
    eps = 16 * np.finfo(dtype).eps
    ratios = []
    for actual, per_env in zip(result, zip(*expected, strict=True), strict=True):
        want = np.stack(per_env)
        assert actual.dtype == dtype and actual.shape == want.shape
        ratio = np.abs(actual - want) / (eps * (1 + np.abs(want)))
        ratios.append(float(ratio.max(initial=0)))
        assert ratios[-1] <= 1, ratios
    impulse, _, _, velocity = result
    assert (impulse[..., 0] >= 0).all()
    budget = np.where(data['new_valid'], data['friction'], 0) * impulse[..., 0]
    assert (np.linalg.norm(impulse[..., 1:], axis=-1) <= budget * (1 + eps)).all()
    np.testing.assert_array_equal(impulse[~data['new_valid']], 0)
    fixed = data['inv_mass'] == 0
    np.testing.assert_array_equal(velocity[fixed], data['cvel'][fixed])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('old,new', [(1, 2), (4, 2), (4, 1), (1, 1)])
def test_normal_supports(dtype, old, new):
    data = _case(dtype, old, new)
    offsets = [-.5, 0, .5, 1] if old == 4 else [.25]
    locations = [-1, 1] if new == 2 else [0]
    data['old_pos'][0, :, 0] += offsets
    data['new_pos'][0, :, 0] += locations
    impulse, achieved, residual, _ = _check(data, 2)
    matrix = np.array([[1.] * new, -np.array(locations)])
    target = np.array([old, -sum(offsets)])
    expected = _faces(matrix, target)
    np.testing.assert_allclose(impulse[0, :, 0], expected, atol=16*np.finfo(dtype).eps, rtol=0)
    np.testing.assert_array_equal((achieved + residual)[0, [2, 4]], target)
    assert bool(residual.any()) == (new == 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mu', [0, .25, 2])
def test_rotated_budget(dtype, mu):
    data = _case(dtype, 1, 1)
    data['old_impulse'][:] = [4, 3, -2]
    data['new_frame'][:] = np.eye(3)
    data['friction'][:] = mu
    impulse, _, residual, _ = _check(data, 1)
    assert bool(residual.any()) == (mu < 2)
    if mu == 2:
        np.testing.assert_array_equal(impulse[0, 0], [3, -2, 4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('old,new', [(0, 2), (2, 0), (0, 0), (2, 3)])
def test_retired(dtype, old, new):
    data = _case(dtype, old, new)
    data['new_valid'][:] = False
    data['new_frame'].fill(np.nan)
    data['friction'].fill(np.nan)
    impulse, achieved, residual, velocity = _check(data, 3)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(achieved, 0)
    np.testing.assert_array_equal(residual[0], [0, 0, old, 0, 0, 0])
    np.testing.assert_array_equal(velocity, data['cvel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tied_slots(dtype):
    data = _case(dtype, 1, 2)
    impulse, achieved, residual, velocity = pgs_patch_transfer(**data, iterations=3)
    choices = np.array([[[1, 0, 0], [0, 0, 0]], [[0, 0, 0], [1, 0, 0]]])
    assert any(np.array_equal(impulse[0], option) for option in choices[:2 if dtype == np.float32 else 1])
    expected = _reference({key: value[0] for key, value in data.items()}, 3)
    for actual, want in zip((achieved, residual, velocity), expected[1:], strict=True):
        np.testing.assert_array_equal(actual[0], want)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reordered_friction_faces(dtype):
    data = _case(dtype, 4, 2)
    data['old_pos'][0, :, 0] += [-.5, 0, .5, 1]
    data['old_impulse'][0, :, 2] = [.5, 0, .5, 1]
    data['new_pos'][0, :, 0] += [-1, 1]
    data['friction'][0] = [.125, 1]
    rays = np.array([[1, 1, 0, 0], [.125, -.125, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]])
    wrench = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, -1, 0, 1]])
    expected = rays @ _faces(wrench @ rays, np.array([4., 2., -1., 1.]))
    result = _check(data, 1)
    np.testing.assert_allclose(result[0][0][:, [0, 2]].ravel(), expected, rtol=0, atol=16*np.finfo(dtype).eps)
    assert result[2].any()
    for key, value in data.items():
        if key.startswith(('old_', 'new_')) or key == 'friction':
            data[key] = value[:, ::-1]
    reordered = _check(data, 1)
    np.testing.assert_array_equal(reordered[0], result[0][:, ::-1])
    for actual, original in zip(reordered[1:], result[1:], strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_mixed_tail(dtype, iterations):
    data = _case(dtype, 4, 3, 129)
    rng = np.random.default_rng(78)
    for key in ('cvel', 'old_impulse'):
        data[key][:] = rng.uniform(-.5, .5, data[key].shape)
    data['old_impulse'][..., 0] += .75
    for name in ('old', 'new'):
        pos = data[name + '_pos']
        pos += rng.uniform(-1, 1, pos.shape)
        data[name + '_valid'][::3, 0] = False
        pos[::3, 0] = np.nan
        data[name + '_body_id'][::4, 1] = [0, 2]
        data[name + '_body_id'][1::3, 2] = [2, 1]
        data[name + '_frame'][1::3, 2, :2] *= -1
    data['old_impulse'][::3, 0] = np.nan
    data['old_valid'][7] = False
    data['old_body_id'][8] = [1, 0]
    data['new_body_id'][9] = [0, 2]
    data['friction'][:] = rng.uniform(.1, .9, (129, 3))
    data['inv_mass'][::2, 1] = 0
    data['inv_inertia'][::2, 1] = 0
    result = _check(data, iterations)
    np.testing.assert_array_equal(result[0][7:10], 0)
    np.testing.assert_array_equal(result[3][7:10], data['cvel'][7:10])
    order = np.roll(np.arange(129), 1)
    shuffled = {key: value[order] for key, value in data.items()}
    repeated = pgs_patch_transfer(**shuffled, iterations=iterations)
    for actual, original in zip(repeated, result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_iterations(dtype):
    with pytest.raises(ValueError, match='nonnegative'):
        pgs_patch_transfer(**_case(dtype, 1, 1), iterations=-1)


def _run(kernel, data, backend, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    count = len(data['pair'])
    batches = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            path = folder / str(index)
            path.mkdir(parents=True)
            outputs, seconds, counts = compile_program(kernel, args, path)
            assert counts['TENSOR_TENSOR'] > 0
        for output, tail in zip(outputs, ((data['new_valid'].shape[1], 3), (1, 6), (1, 6),
                                          data['cvel'].shape[1:]), strict=True):
            assert output.shape == (128, 1, *tail) and output.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    return tuple(np.concatenate(parts).reshape(-1, *shape)[:count] for parts, shape in zip(
        zip(*batches, strict=True), (data['new_pos'].shape[1:], (6,), (6,), data['cvel'].shape[1:]), strict=True))


def _live(data, prefix):
    ids = data[prefix + '_body_id']
    pair = data['pair'][:, None]
    return data[prefix + '_valid'] & ((ids == pair).all(-1) | (ids == pair[..., ::-1]).all(-1))


def _kernel_check(data, iterations, outputs):
    from neuron_sim.solver.pgs.pgs_patch_transfer import kernel as pgs_patch_transfer

    expected = reference(**data, iterations=iterations)
    for name, actual, wanted in zip(pgs_patch_transfer.BINDING.writes, outputs, expected, strict=True):
        assert actual.shape == wanted.shape and actual.dtype == wanted.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(wanted).all()
        error = np.abs(actual.astype(float) - wanted)
        ratio = error / (LIMIT * (1 + np.abs(wanted.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], wanted[worst])
    impulse, achieved, _, velocity = outputs
    live = _live(data, 'new')
    np.testing.assert_array_equal(impulse[~live].view(np.uint32), 0)
    assert (impulse[..., 0] >= 0).all()
    radius = data['friction'][live] * impulse[live, 0]
    assert (np.linalg.norm(impulse[live, 1:], axis=-1) <= radius + LIMIT * (1 + radius)).all()
    idle = ~live.any(1) | ~_live(data, 'old').any(1) | (iterations == 0)
    np.testing.assert_array_equal(impulse[idle].view(np.uint32), 0)
    np.testing.assert_array_equal(achieved[idle].view(np.uint32), 0)
    bodies = np.arange(velocity.shape[1])
    untouched = (data['pair'][:, :, None] != bodies).all(1) | idle[:, None]
    untouched |= (data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any((2, 3))
    np.testing.assert_array_equal(velocity[untouched].view(np.uint32), data['cvel'][untouched].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_transitions(backend, tmp_path):
    from neuron_sim.solver.pgs.pgs_patch_transfer import kernel as pgs_patch_transfer

    kernel = pgs_patch_transfer.build(old_slots=3, new_slots=2, nbody=3, iterations=2)
    data = _case(np.float32, 3, 2)
    data['old_valid'][:] = [True, False, False]
    data['old_pos'][0, 0, 0] += .25
    data['new_pos'][0, :, 0] += [-1, 1]

    def launch(name):
        outputs = _run(kernel, data, backend, tmp_path / name)
        _kernel_check(data, 2, outputs)
        return outputs

    expanded = launch('expand')
    np.testing.assert_array_equal(expanded[0][0, :, 0], [.375, .625])
    data['old_valid'][:] = True
    data['new_valid'][0, 1] = False
    data['new_pos'][:] = data['center'][:, None]
    shrunk = launch('shrink')
    np.testing.assert_array_equal(shrunk[2][0], [0, 0, 0, 0, -.25, 0])
    data['old_pos'][:] = data['center'][:, None]
    data['old_impulse'][:] = [1, 1, -.5]
    data['new_frame'][:] = np.eye(3)
    data['friction'][:] = 2
    rotated = launch('rotate')
    np.testing.assert_array_equal(rotated[0][0, 0], [3, -1.5, 3])
    data['friction'][:] = .25
    limited = launch('limit')
    assert limited[0][0, 0, 0] > 3 and limited[2].any()
    data['new_valid'][:] = False
    data['new_frame'].fill(np.nan)
    data['friction'].fill(np.nan)
    retired = launch('retire')
    np.testing.assert_array_equal(retired[2][0], [3, -1.5, 3, 0, 0, 0])


def _mixed(count):
    data = _case(np.float32, 4, 3, count)
    rng = np.random.default_rng(178)
    data['pair'][1::3] = [2, 0]
    data['center'] += rng.uniform(-.5, .5, (count, 3))
    data['cvel'][:] = rng.uniform(-.5, .5, data['cvel'].shape)
    data['old_impulse'] += rng.uniform(-.5, .5, data['old_impulse'].shape)
    data['friction'][:] = rng.uniform(.05, 1., (count, 3))
    for prefix in ('old', 'new'):
        pos = data[prefix + '_pos']
        pos[:] = data['center'][:, None] + rng.uniform(-1, 1, pos.shape)
        ids = data[prefix + '_body_id']
        ids[:] = data['pair'][:, None]
        ids[::4, 1] = [0, 1]
        ids[1::2, 2] = data['pair'][1::2, ::-1]
        data[prefix + '_frame'][1::2, 2, :2] *= -1
        data[prefix + '_valid'][::3, 0] = False
        pos[::3, 0] = np.nan
        data[prefix + '_frame'][::3, 0] = np.nan
    data['old_impulse'][::3, 0] = np.nan
    data['friction'][::3, 0] = np.nan
    data['old_valid'][2::11] = False
    data['new_valid'][3::13] = False
    data['inv_mass'][::2, 1] = 0
    data['inv_inertia'][::2, 1] = 0
    data['inv_inertia'][:, 0] = 0
    return data


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,iterations', [(7, 0), (7, 1), (129, 3)])
def test_mixed(backend, tmp_path, count, iterations):
    from neuron_sim.solver.pgs.pgs_patch_transfer import kernel as pgs_patch_transfer

    data = _mixed(count)
    kernel = pgs_patch_transfer.build(old_slots=4, new_slots=3, nbody=3, iterations=iterations)
    outputs = _run(kernel, data, backend, tmp_path)
    _kernel_check(data, iterations, outputs)
    if iterations > 1:
        single = reference(**data, iterations=1)
        assert np.max(np.abs(single[0] - outputs[0])) > .01
        assert outputs[0][-1].any()


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_history_owner(backend, tmp_path):
    from neuron_sim.solver.pgs.pgs_patch_transfer import kernel as pgs_patch_transfer

    data = _case(np.float32, 3, 2, 7)
    data['old_body_id'][:, 0] = [0, 2]
    data['old_impulse'][:, 0] = [16, 3, -4]
    data['xipos'][:, 0] = np.nan
    data['cvel'][:, 0, 2] = -0.
    data['old_body_id'][:, 1] = [2, 1]
    data['old_frame'][:, 1, :2] *= -1
    data['new_body_id'][:, 0] = [1, 0]
    data['new_body_id'][:, 1] = [2, 1]
    data['new_frame'][:, 1, :2] *= -1
    kernel = pgs_patch_transfer.build(old_slots=3, new_slots=2, nbody=3, iterations=2)
    actual = _run(kernel, data, backend, tmp_path / 'correct')
    _kernel_check(data, 2, actual)
    np.testing.assert_array_equal(actual[0][:, :, 0], np.tile([0, 2], (7, 1)))
    wrong = dict(data, old_body_id=data['old_body_id'].copy())
    wrong['old_body_id'][-1, 0] = data['pair'][-1]
    corrupted = _run(kernel, wrong, backend, tmp_path / 'misassigned')
    _kernel_check(wrong, 2, corrupted)
    for before, after in zip(actual, corrupted, strict=True):
        np.testing.assert_array_equal(before[:-1], after[:-1])
    with pytest.raises(AssertionError, match='impulse'):
        _kernel_check(data, 2, corrupted)


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_unilateral_and_ties(backend, tmp_path):
    from neuron_sim.solver.pgs.pgs_patch_transfer import kernel as pgs_patch_transfer

    data = _case(np.float32, 1, 2, 7)
    data['old_frame'][:3, 0, :2] *= -1
    data['old_impulse'][1:3, 0, 2] = 2
    data['friction'][2] = 1
    data['old_body_id'][3] = [1, 0]
    data['new_body_id'][4] = [0, 2]
    data['new_frame'][5, 0] = [[0, .6, .8], [1, 0, 0], [0, .8, -.6]]
    data['friction'][5] = 1
    kernel = pgs_patch_transfer.build(old_slots=1, new_slots=2, nbody=3, iterations=1)
    outputs = _run(kernel, data, backend, tmp_path)
    _kernel_check(data, 1, outputs)
    np.testing.assert_array_equal(outputs[0][:2], 0)
    np.testing.assert_array_equal(outputs[0][2, 0], [.5, 0, .5])
    np.testing.assert_array_equal(outputs[0][-1], [[1, 0, 0], [0, 0, 0]])
