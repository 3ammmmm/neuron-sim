"""Closed-form patches and independent contact-space response probes.

The same supplied contacts run through both instruction simulators.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.noslip.noslip_patch_motion.reference import noslip_patch_motion
from neuron_sim.solver.noslip.noslip_patch_motion.reference import noslip_patch_motion as reference
from tests.support import compiled


def _reference_scene(dtype, count=2, nenv=1):
    shape = (nenv, count)
    return dict(
        cvel=np.zeros((nenv, 3, 6), dtype), xipos=np.zeros((nenv, 3, 3), dtype),
        inv_mass=np.tile(np.array([0, 1, 1], dtype), (nenv, 1)),
        inv_inertia=np.tile(np.eye(3, dtype=dtype), (nenv, 3, 1, 1)) * np.array([0, 1, 1], dtype)[None, :, None, None],
        body_id=np.tile([0, 1], (*shape, 1)), pos=np.zeros((*shape, 3), dtype),
        frame=np.tile(np.eye(3, dtype=dtype)[[2, 0, 1]], (*shape, 1, 1)), valid=np.ones(shape, bool),
        patch_id=np.zeros(shape, int), normal_impulse=np.ones(shape, dtype),
        friction=np.full(shape, 8, dtype), used=np.zeros(shape, dtype),
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_translation(dtype):
    data = _reference_scene(dtype)
    data['pos'][0, :, 0] = [-3, 1]
    data['normal_impulse'][0] = [1, 3]
    data['cvel'][0, 1, 3:] = [4, -8, 7]
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0], [[4, -8, 0, 0]] * 2)
    np.testing.assert_array_equal(impulse[0], [[-1, 2, 0], [-3, 6, 0]])
    np.testing.assert_array_equal(velocity[0, 1], [0, 0, 0, 0, 0, 7])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('spin', [-4, 2])
def test_reference_spin(dtype, spin):
    data = _reference_scene(dtype)
    data['pos'][0, :, 0] = [-1, 1]
    data['cvel'][0, 1, 2] = spin
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0], [[0, 0, 0, spin]] * 2)
    np.testing.assert_array_equal(impulse[0], [[0, spin / 2, 0], [0, -spin / 2, 0]])
    np.testing.assert_array_equal(velocity, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 2])
def test_point_limit(dtype, count):
    data = _reference_scene(dtype, count)
    data['pos'][..., 0] = 1
    data['cvel'][0, 1, 2] = 4
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0], [[0, 4, 0, 0]] * count)
    np.testing.assert_array_equal(impulse[0], [[0, -2 / count, 0]] * count)
    np.testing.assert_array_equal(velocity[0, 1], [0, 0, 2, 0, -2, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_remaining_budget(dtype):
    data = _reference_scene(dtype)
    data['pos'][0, :, 0] = [-1, 1]
    data['friction'][:] = 2
    data['used'][:] = 1.5
    data['cvel'][0, 1, [2, 4]] = [2, 14]
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0], [[0, 14, 0, 2]] * 2)
    np.testing.assert_array_equal(impulse[0], [[0, -1.5, 0], [0, -2, 0]])
    np.testing.assert_array_equal(velocity[0, 1], [0, 0, 1.5, 0, 10.5, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversed_head(dtype):
    data = _reference_scene(dtype)
    data['pos'][0, :, 0] = [-1, 1]
    data['body_id'][0, 0] = [1, 0]
    data['frame'][0, 0, [0, 2]] *= -1
    data['cvel'][0, 1, 2] = 4
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0], [[0, 0, 0, 4]] * 2)
    np.testing.assert_array_equal(impulse[0], [[0, -2, 0], [0, -2, 0]])
    np.testing.assert_array_equal(velocity, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['empty', 'invalid', 'load', 'spent', 'fixed', 'friction', 'rest'])
def test_no_change(dtype, case):
    data = _reference_scene(dtype, 0 if case == 'empty' else 2)
    if case != 'rest':
        data['cvel'][0, 1, 3] = 3
    if case == 'invalid':
        data['valid'][0, 0] = False
        data['patch_id'][0, 1] = -1
        data['body_id'][:] = 99
        data['pos'][:] = np.nan
    elif case == 'load':
        data['normal_impulse'][0] = [0, -5]
    elif case == 'spent':
        data['used'][:] = 17
    elif case == 'fixed':
        data['inv_mass'][:] = 0
        data['inv_inertia'][:] = 0
    elif case == 'friction':
        data['friction'][:] = 0
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(velocity, data['cvel'])
    if case in ('spent', 'fixed', 'friction'):
        np.testing.assert_array_equal(fit[0], [[3, 0, 0, 0]] * 2)
    else:
        np.testing.assert_array_equal(fit, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_patch_identity_and_shared_velocity(dtype):
    data = _reference_scene(dtype, 4)
    data['body_id'][0, 0] = [1, 2]
    data['patch_id'][0] = [3, 5, 3, 3]
    data['normal_impulse'][0] = [5, 2, 1, 100]
    data['valid'][0, 3] = False
    data['friction'][:] = 1
    data['cvel'][0, 1, 3] = 7
    fit, impulse, velocity = noslip_patch_motion(**data)
    np.testing.assert_array_equal(fit[0, :, 0], [-4, 6, 7, 0])
    np.testing.assert_array_equal(impulse[0, :, 0], [2, -2, -1, 0])
    np.testing.assert_array_equal(velocity[0, :, 3], [0, 2, 2])


def _reference(cvel, xipos, inv_mass, inv_inertia, body_id, pos, frame, valid,
               patch_id, normal_impulse, friction, used):
    velocity = cvel.copy()
    fit = np.zeros((len(pos), 4))
    impulse = np.zeros_like(pos)
    pairs = np.sort(body_id, axis=1)
    keys = np.column_stack((pairs, patch_id))
    for low, high, patch in np.unique(keys[valid], axis=0):
        slots = np.flatnonzero(valid & (keys == [low, high, patch]).all(axis=1) & (normal_impulse > 0))
        if not slots.size:
            continue
        head = slots[0]
        signs = np.where(body_id[slots, 0] == low, 1, -1)
        normal = signs[0] * frame[head, 0]
        axes = frame[head, 1:]
        loads = normal_impulse[slots]
        center = np.average(pos[slots], axis=0, weights=loads)
        design = np.tile(np.eye(2), (len(slots), 1))
        if len(slots) > 1:
            turn = np.cross(normal, pos[slots] - center) @ axes.T
            design = np.column_stack((design, turn.ravel()))
        weighted = design.T * np.repeat(loads, 2)
        fit_map = np.linalg.solve(weighted @ design, weighted)

        def relative(state, points=pos[slots], bodies=(low, high), tangents=axes):
            speeds = [state[body, 3:] + np.cross(state[body, :3], points - xipos[body]) for body in bodies]
            return ((speeds[1] - speeds[0]) @ tangents.T).ravel()

        motion = fit_map @ relative(velocity)
        fit[slots, :3] = motion[:2] @ axes
        if len(motion) == 3:
            fit[slots, 3] = motion[2]
        probes = []
        for slot in slots:
            for axis in axes:
                step = np.zeros_like(cvel)
                for body, force in ((low, -axis), (high, axis)):
                    step[body, :3] = inv_inertia[body] @ np.cross(pos[slot] - xipos[body], force)
                    step[body, 3:] = inv_mass[body] * force
                probes.append(step)
        matrix = np.column_stack([relative(step) for step in probes])
        action = fit_map.T @ np.linalg.solve(fit_map @ matrix @ fit_map.T, -motion)
        radius = max(0, friction[head] * sum(loads) - used[head])
        if np.linalg.norm(action) > radius:
            action *= radius / np.linalg.norm(action)
        impulse[slots] = signs[:, None] * (action.reshape(-1, 2) @ axes)
        velocity += np.einsum('i,ijk->jk', action, probes)
    return fit, impulse, velocity


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_response(dtype, nenv):
    rng = np.random.default_rng(320)
    data = _reference_scene(dtype, 6, nenv)
    for name in ('xipos', 'cvel'):
        data[name][:] = rng.uniform(-0.5, 0.5, data[name].shape)
    data['inv_mass'][:, 1:] = rng.uniform(0.5, 1.5, (nenv, 2))
    factor = rng.uniform(-0.4, 0.4, (nenv, 2, 3, 3))
    data['inv_inertia'][:, 1:] = np.eye(3) + factor @ factor.swapaxes(-1, -2)
    data['body_id'][:] = [[1, 2], [0, 1], [2, 1], [0, 1], [1, 2], [0, 1]]
    data['patch_id'][:] = [4, 4, 4, 4, 4, 9]
    data['pos'][:] = [[0, -1, 0], [-1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0.25, 0.5, 0]]
    data['frame'][:, [0, 2, 4]] = np.eye(3)
    data['frame'][:, 2, :2] *= -1
    rotation = np.array([[0.8, 0, -0.6], [0, 1, 0], [0.6, 0, 0.8]], dtype)
    data['pos'][:] = data['pos'] @ rotation
    data['frame'][:] = data['frame'] @ rotation
    data['normal_impulse'][:] = rng.uniform(0.5, 1.5, (nenv, 6))
    data['friction'][:] = [1, 0.125, 1, 0.125, 1, 0.25]
    data['used'][:] = rng.uniform(0, 0.1, (nenv, 1))
    data['valid'][1::3, 4] = False
    data['normal_impulse'][2::4, 3] = 0
    original = {name: value.copy() for name, value in data.items()}
    samples = [value.astype(float) if value.dtype == dtype else value for value in data.values()]
    expected = [_reference(*sample) for sample in zip(*samples, strict=True)]
    result = noslip_patch_motion(**data)
    for name, value in data.items():
        np.testing.assert_array_equal(value, original[name])
    np.testing.assert_array_equal(result[2][:, 0], data['cvel'][:, 0])
    for actual in result[:2]:
        np.testing.assert_array_equal(actual[~data['valid'] | (data['normal_impulse'] == 0)], 0)
    for actual, field in zip(result, zip(*expected, strict=True), strict=True):
        reference = np.stack(field)
        assert actual.shape == reference.shape and actual.dtype == dtype
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        error = np.abs(actual - reference)
        assert np.all(error <= bound)
    order = rng.permutation(nenv)
    reordered = noslip_patch_motion(**{name: value[order] for name, value in data.items()})
    for actual, permuted in zip(result, reordered, strict=True):
        np.testing.assert_array_equal(actual[order], permuted)


LIMIT = 16 * np.finfo(np.float32).eps


def _kernel_scene(nenv, count=4):
    shape = (nenv, count)
    mass = np.tile(np.array([0, 1, 1.5], np.float32), (nenv, 1))
    return dict(cvel=np.zeros((nenv, 3, 6), np.float32), xipos=np.zeros((nenv, 3, 3), np.float32),
                inv_mass=mass, inv_inertia=mass[..., None, None] * np.eye(3, dtype=np.float32),
                body_id=np.tile(np.array([0, 1], np.int32), (*shape, 1)), pos=np.zeros((*shape, 3), np.float32),
                frame=np.tile(np.eye(3, dtype=np.float32)[[2, 0, 1]], (*shape, 1, 1)),
                valid=np.ones(shape, bool), patch_id=np.zeros(shape, np.int32),
                normal_impulse=np.ones(shape, np.float32), friction=np.full(shape, 4, np.float32),
                used=np.zeros(shape, np.float32))


def _reductions(data):
    result = np.zeros((*data['valid'].shape, 6), np.float32)
    for env, valid in enumerate(data['valid']):
        pairs = np.sort(data['body_id'][env], axis=1)
        tags = data['patch_id'][env]
        loads = data['normal_impulse'][env]
        active = valid & (tags >= 0) & (loads > 0) & (pairs[:, 0] != pairs[:, 1])
        for head in np.flatnonzero(active):
            if result[env, head, 0]:
                continue
            group = active & (tags == tags[head]) & np.all(pairs == pairs[head], axis=1)
            points = data['pos'][env, group]
            total = loads[group].sum()
            center = np.average(points, axis=0, weights=loads[group])
            tangent = (points - center) @ data['frame'][env, head, 1:].T
            moment = np.average(np.sum(tangent**2, axis=1), weights=loads[group])
            radius = max(0, data['friction'][env, head] * total - data['used'][env, head])
            result[env, group] = [total, *center, moment, radius]
    return result


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_patch_motion import kernel as device

    level = request.param
    if level == 'trn2':
        compiler = compiled.fresh()

    def check(data, diagnostics=True):
        nenv, count = data['valid'].shape
        kernel = device.build(nbody=data['cvel'].shape[1], nslot=count, diagnostics=diagnostics)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=nenv, **data)):
            if level == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path_factory.mktemp('noslip_patch_motion')
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                counts = compiler.instruction_counts(folder)
                assert counts['TENSOR_TENSOR'] and counts['RECIPROCAL']
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        stats = _reductions(data)
        expected = reference(**data)
        if diagnostics:
            expected = (*expected, stats)
        actual = []
        for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
            assert all(part.shape[:2] == (128, 1) and part.dtype == np.float32 for part in parts)
            field = np.concatenate(parts).reshape(-1, *target.shape[1:])[:nenv]
            assert np.isfinite(field).all()
            error = np.abs(field.astype(float) - target)
            ratio = error / (LIMIT * (1 + np.abs(target.astype(float))))
            assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
            actual.append(field)
        inactive = stats[..., 0] == 0
        fixed = data['inv_mass'] == 0
        for name, field in zip(kernel.writes, actual, strict=True):
            if name != 'cvel':
                assert not field[inactive].view(np.uint32).any()
        np.testing.assert_array_equal(actual[2][fixed].view(np.uint32), data['cvel'][fixed].view(np.uint32))
        return actual

    return check


def test_single(run):
    data = _kernel_scene(1, 1)
    data['cvel'][0, 1] = [0, 0, 5, 3, 4, 2]
    data['used'][:] = 2
    motion, impulse, _, stats = run(data)
    assert motion[0, 0, 3] == 0 and stats[0, 0, 5] == 2
    assert abs(np.linalg.norm(impulse) - 2) <= LIMIT * 3


def test_kernel_spin(run):
    data = _kernel_scene(7)
    data['pos'][:, :, :2] = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    data['cvel'][:, 1, 2] = [-4, 2, -1, 3, 0, 1, -2]
    data['body_id'][:, ::2] = [1, 0]
    data['frame'][:, ::2, :2] *= -1
    motion, impulse, velocity, _ = run(data)
    assert motion[0, 0, 3] < -3 and impulse[0, 0, 1] > 0
    assert np.max(np.abs(velocity)) <= LIMIT


def test_shared_order(run):
    data = _kernel_scene(7)
    data['body_id'][:] = [[1, 2], [0, 1], [2, 1], [0, 1]]
    data['frame'][:, 2, :2] *= -1
    data['patch_id'][:] = [3, 9, 3, 3]
    data['cvel'][:, 1, 3] = 3
    data['cvel'][:, 2, 3] = -1
    data['friction'][:] = [.5, 1, .5, .25]
    motion, _, _, stats = run(data)
    assert motion[0, 3, 0] > motion[0, 1, 0] > 2
    assert motion[0, 0, 0] < -2 and stats[0, 0, 0] == 2


def test_empty(run):
    data = _kernel_scene(7)
    data['valid'][:, 0] = False
    data['pos'][:, 0] = np.nan
    data['body_id'][:, 0] = [-1, 999]
    data['patch_id'][:, 1] = -1
    data['normal_impulse'][:, 2] = -.5
    data['body_id'][:, 3] = [2, 2]
    data['cvel'][:] = np.arange(18).reshape(3, 6)
    motion, impulse, velocity, stats = run(data)
    assert not any(field.any() for field in (motion, impulse, stats))
    np.testing.assert_array_equal(velocity, data['cvel'])


def test_no_response(run):
    data = _kernel_scene(7)
    data['cvel'][:, 0, 4] = -2
    data['inv_mass'][::2] = data['inv_inertia'][::2] = 0
    data['used'][1::2] = 17
    motion, impulse, velocity, _ = run(data)
    assert motion.any() and not impulse.view(np.uint32).any()
    np.testing.assert_array_equal(velocity.view(np.uint32), data['cvel'].view(np.uint32))


def test_new_frame(run):
    data = _kernel_scene(7)
    data['cvel'][:, 1, 3] = 4
    data['friction'][:] = .5
    data['patch_id'][:] = [16777217, 16777216, 16777217, 16777216]
    before = run(data)
    data['patch_id'][:, 1] = 16777217
    data['patch_id'][:, 3] = 65537
    after = run(data)
    assert before[3][0, 0, 0] == 2 and after[3][0, 0, 0] == 3
    assert before[0][0, 0, 0] != after[0][0, 0, 0]


def test_mixed_tail(run):
    data = _kernel_scene(129)
    rng = np.random.default_rng(132)
    for name in ('cvel', 'xipos'):
        data[name][:] = rng.uniform(-.5, .5, data[name].shape)
    factor = rng.uniform(-.4, .4, (129, 2, 3, 3))
    data['inv_inertia'][:, 1:] = np.eye(3) + factor @ factor.swapaxes(-1, -2)
    data['body_id'][:] = [[2, 1], [0, 1], [1, 2], [1, 2]]
    data['frame'][:, 0, :2] *= -1
    data['pos'][:] = [[-1, 0, 0], [.25, .5, 0], [1, 0, 0], [0, 1, 0]]
    rotation = np.array([[.8, 0, -.6], [0, 1, 0], [.6, 0, .8]], np.float32)
    for name in ('frame', 'pos'):
        data[name][:] = data[name] @ rotation
    data['normal_impulse'][:] = rng.uniform(.5, 1.5, (129, 4))
    data['normal_impulse'][::5, 3] = 0
    data['valid'][1::3, 0] = False
    data['patch_id'][::4, 2] = 5
    data['friction'][:] = [.25, .125, .25, .25]
    data['used'][:] = rng.uniform(0, .1, (129, 1))
    motion, impulse, velocity, _ = run(data)
    for field in (motion, impulse, velocity):
        assert np.any(field[0] != field[-1])


def test_unclipped_pair(run):
    data = _kernel_scene(7)
    data['body_id'][:] = [1, 2]
    data['pos'][:, :, :2] = [[-1, 0], [1, 0], [0, 1], [0, 0]]
    data['normal_impulse'][:] = [1, 3, 2, 2]
    data['xipos'][:, 1:] = [[-.5, 0, .25], [.25, -.5, -.5]]
    data['cvel'][:, 1] = [.25, 0, -.5, .5, -.25, 0]
    data['cvel'][:, 2] = [0, -.25, .75, -.5, .25, 0]
    motion, impulse, velocity = run(data, diagnostics=False)
    assert np.all(motion[..., 3] > 1) and np.linalg.norm(impulse[0]) < 1
    assert np.all(np.any(velocity[:, 1:] != data['cvel'][:, 1:], axis=-1))
