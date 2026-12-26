"""Independent pose, spatial Jacobian and conservation checks for the switchable latch.

Replay dynamic frame pairs independently on both simulation levels.
"""

import inspect
from itertools import count as counter
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maxcoord_latch import static as schema
from neuron_sim.constraint.maximal.maxcoord_latch import reference as latch
from neuron_sim.constraint.maximal.maxcoord_latch.static import BINDING, HISTORY
from neuron_sim.constraint.maximal.maxcoord_latch.reference import LatchResult, run
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, count=7):
    rng = np.random.default_rng(5809)
    shape = (count, 2, 3)

    def rotations():
        raw = rng.normal(size=(count, 2, 4))
        return raw / np.linalg.norm(raw, axis=-1, keepdims=True)

    basis = rng.normal(scale=0.25, size=(*shape, 3))
    data = dict(xpos=rng.uniform(-0.5, 0.5, shape), xquat=rotations(), local_quat=rotations(),
                local_pos=rng.uniform(-0.3, 0.3, shape), velocity=rng.normal(size=shape),
                omega=rng.normal(size=shape), inv_inertia=basis @ basis.swapaxes(-1, -2) + np.eye(3),
                inv_mass=rng.uniform(0.5, 1.5, (count, 2)), beta=rng.uniform(0.05, 0.2, count),
                dt=rng.uniform(0.1, 0.2, count))
    return {name: value.astype(dtype) for name, value in data.items()}


def _reference_check(actual, reference, terms=None):
    scale = np.abs(reference) if terms is None else terms
    ratio = np.abs(actual.astype(np.float64) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    peak = np.max(ratio, initial=0)
    assert peak <= 1


def _pose(operation, *args):
    point, rotation = np.empty(3), np.empty(4)
    operation(point, rotation, *args)
    return point, rotation


def _dense(data, index, saved):
    def row(name):
        return data[name][index].astype(np.float64)

    centers = row('xpos')
    first, second = [_pose(mujoco.mju_mulPose, *parts) for parts in zip(
        centers, row('xquat'), row('local_pos'), row('local_quat'), strict=True)]
    error = np.zeros(6)
    if saved is None:
        saved = _pose(mujoco.mju_mulPose, *_pose(mujoco.mju_negPose, *first), *second)
        target = second[0]
    else:
        target, rotation = _pose(mujoco.mju_mulPose, *first, *saved)
        error[:3] = second[0] - target
        local = np.empty(3)
        mujoco.mju_subQuat(local, second[1], rotation)
        mujoco.mju_rotVecQuat(error[3:], local, rotation)

    jacobian = np.empty((6, 12))
    mobility = np.zeros((12, 12))
    for body, point in enumerate((target, second[0])):
        start = body * 6
        block = np.eye(6)
        block[:3, 3:] = np.cross(np.eye(3), point - centers[body]).T
        jacobian[:, start:start + 6] = block if body else -block
        mobility[start:start + 3, start:start + 3] = np.eye(3) * row('inv_mass')[body]
        mobility[start + 3:start + 6, start + 3:start + 6] = row('inv_inertia')[body]
    twist = np.column_stack((row('velocity'), row('omega'))).ravel()
    response = jacobian @ mobility @ jacobian.T
    relative = jacobian @ twist
    singular = np.linalg.matrix_rank(response) < 6
    rhs = -relative - row('beta') * error / row('dt')
    impulse = np.zeros(6) if singular else np.linalg.solve(response, rhs)
    updated = (twist + mobility @ jacobian.T @ impulse).reshape(2, 6)
    return dict(ref_pos=saved[0], ref_quat=saved[1], error=error, response=response,
                relative_velocity=relative, impulse=impulse, velocity=updated[:, :3], omega=updated[:, 3:],
                no_response=singular)


def _verify(data, result, history):
    active = np.flatnonzero(result.locked)
    rows = [_dense(data, index, history[index]) for index in active]
    for index, row in zip(active, rows, strict=True):
        history[index] = row['ref_pos'], row['ref_quat']
    for name in rows[0] if rows else ():
        actual = getattr(result, name)[active]
        expected = np.array([row[name] for row in rows])
        if name == 'no_response':
            np.testing.assert_array_equal(actual, expected)
        else:
            _reference_check(actual, expected)
    for index in np.flatnonzero(~result.locked):
        history[index] = None
    assert result.no_response[~result.locked].all()
    np.testing.assert_array_equal(result.ref_quat[~result.locked], np.tile([1, 0, 0, 0], ((~result.locked).sum(), 1)))
    for name in ('ref_pos', 'error', 'relative_velocity', 'response'):
        np.testing.assert_array_equal(getattr(result, name)[~result.locked], 0)
    np.testing.assert_array_equal(result.impulse[result.no_response], 0)
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
    keep = fixed | result.no_response[:, None]
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[keep].tobytes() == data[name][keep].tobytes()


def _state(result):
    return {name: getattr(result, name) for name in schema.HISTORY}


def test_contract(dtype):
    assert schema.BINDING is latch.BINDING
    assert schema.BINDING.reads == tuple(inspect.signature(latch.run).parameters)
    assert schema.BINDING.writes == latch.LatchResult._fields
    assert (schema.CAPACITY, schema.NBODY, schema.NROW) == (1, 2, 6)
    assert 'impulse' not in schema.BINDING.reads
    data = _inputs(dtype, 1)
    before = {name: value.copy() for name, value in data.items()}
    result = latch.run(**data, lock=True)
    fields = data | result._asdict()
    assert {spec.name for spec in schema.FIELDS} == set(schema.BINDING.reads + schema.BINDING.writes)
    for spec in schema.FIELDS:
        if spec.name in fields:
            assert fields[spec.name].shape == (1, *spec.shape)
            assert fields[spec.name].dtype == (bool if spec.kind == 'bool' else dtype)
    for name in before:
        np.testing.assert_array_equal(data[name], before[name])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_common_motion_and_momentum(dtype, count):
    data = _inputs(dtype, count)
    result = latch.run(**data, lock=True)
    assert result.captured.all() and result.locked.all() and not result.released.any()
    _verify(data, result, [None] * count)
    centers = data['xpos'].astype(float)
    inertia = np.linalg.inv(data['inv_inertia'].astype(float))
    mass = 1 / data['inv_mass'].astype(float)[..., None]
    linear = mass * data['velocity']
    spin = np.einsum('ebij,ebj->ebi', inertia, data['omega'])
    orbital = np.cross(centers, linear)
    final = mass * result.velocity
    angular = np.cross(centers, final) + np.einsum('ebij,ebj->ebi', inertia, result.omega)
    _reference_check(final.sum(1).astype(dtype), linear.sum(1), np.abs(linear).sum(1))
    _reference_check(angular.sum(1).astype(dtype), (spin + orbital).sum(1), (np.abs(spin) + np.abs(orbital)).sum(1))
    _reference_check(result.omega[:, 1], result.omega[:, 0].astype(float))
    common = result.velocity[:, 0].astype(float) + np.cross(result.omega[:, 0], centers[:, 1] - centers[:, 0])
    _reference_check(result.velocity[:, 1], common)


@pytest.mark.parametrize('end', [0, 1])
def test_moving_prescribed_end(dtype, end):
    data = _inputs(dtype)
    data['inv_inertia'][:, end] = 0
    data['inv_mass'][:, end] = 0
    data['velocity'][:, end, 0] = -0.0
    result = latch.run(**data, lock=True)
    assert result.locked.all()
    _verify(data, result, [None] * 7)


def test_rank_loss_and_recovery(dtype):
    data = _inputs(dtype)
    history = [None] * 7
    saved = data['inv_inertia'].copy()
    data['inv_inertia'][:2] = 0
    data['inv_inertia'][2] = np.diag([1, 1, 0])
    data['inv_mass'][0] = 0
    with np.errstate(all='raise'):
        result = latch.run(**data, lock=True)
    assert result.locked.all() and result.captured.all()
    _verify(data, result, history)
    np.testing.assert_array_equal(result.no_response, np.arange(7) < 3)
    data['inv_inertia'] = saved
    data['inv_mass'][0] = 1
    data['xpos'][:, 1, 0] += 0.25
    held = latch.run(**data, lock=True, **_state(result))
    assert not held.captured.any() and not held.no_response.any()
    _verify(data, held, history)


def test_release_rebuild(dtype):
    data = _inputs(dtype)
    first = latch.run(**data, lock=True)
    assert np.linalg.norm(first.impulse) > 0
    data.update(velocity=first.velocity.copy(), omega=first.omega.copy())
    data['velocity'][:, 0] += 1
    data['omega'][:, 1] -= 2
    data['xpos'][:, 1] += 0.3
    data['xquat'][:, 1] = [0, 0, 1, 0]
    opened = latch.run(**data, lock=False, **_state(first))
    assert opened.released.all() and not opened.locked.any()
    _verify(data, opened, [None] * 7)
    rebuilt = latch.run(**data, lock=True, **_state(opened))
    assert rebuilt.captured.all() and rebuilt.locked.all()
    _verify(data, rebuilt, [None] * 7)


def test_rigid_spin_release(dtype):
    data = _inputs(dtype, 1)
    data['xpos'][:] = [[0, 0, 0], [2, 0, 0]]
    data['xquat'][:] = data['local_quat'][:] = [1, 0, 0, 0]
    data['local_pos'][:] = [[0, 1, 0], [0, 0, 1]]
    data['omega'][:] = [0, 0, 3]
    data['velocity'][:] = [[1, -2, 0], [1, 4, 0]]
    first = latch.run(**data, lock=True)
    np.testing.assert_array_equal(first.ref_pos, [[2, -1, 1]])
    np.testing.assert_array_equal(first.impulse, 0)
    opened = latch.run(**data, lock=False, **_state(first))
    assert opened.released.all()
    np.testing.assert_array_equal(opened.velocity, [[[1, -2, 0], [1, 4, 0]]])
    np.testing.assert_array_equal(opened.omega, data['omega'])


def test_mixed_history(dtype):
    count = 129
    data = _inputs(dtype, count)
    data['inv_inertia'][::11, 0] = 0
    data['inv_mass'][::11, 0] = 0
    data['inv_inertia'][::17] = 0
    history = [None] * count
    state = {}
    previous = np.zeros(count, bool)
    for step in range(8):
        phase = np.arange(count) + step
        lock, valid, reset = phase % 5 < 3, phase % 13 != 0, phase % 19 == 0
        active = lock & valid
        previous = previous & ~reset
        for index in np.flatnonzero(reset):
            history[index] = None
        data['xpos'][:, 1, 2] += 0.03
        data['xquat'][:, 0] = np.roll(data['xquat'][:, 0], 1, axis=0)
        data['velocity'][:, 1, 0] -= 0.1
        result = latch.run(**data, lock=lock, valid=valid, reset=reset, **state)
        np.testing.assert_array_equal(result.locked, active)
        np.testing.assert_array_equal(result.captured, active & ~previous)
        np.testing.assert_array_equal(result.released, ~active & previous)
        if state:
            held = active & previous
            for name in ('ref_pos', 'ref_quat'):
                np.testing.assert_array_equal(getattr(result, name)[held], state[name][held])
        _verify(data, result, history)
        state = _state(result)
        previous = active
        data.update(velocity=result.velocity.copy(), omega=result.omega.copy())


def test_invalid_history_and_flags(dtype):
    data = _inputs(dtype)
    with pytest.raises(ValueError, match='reference'):
        latch.run(**data, lock=True, locked=True)
    with pytest.raises(ValueError, match='boolean'):
        latch.run(**data, lock=1)
    data['dt'].fill(0)
    with pytest.raises(ValueError, match='positive dt'):
        latch.run(**data, lock=True)
    result = latch.run(**data, lock=True, valid=False, locked=True)
    assert result.released.all() and not result.locked.any()
    _verify(data, result, [None] * 7)


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    from neuron_sim.constraint.maximal.maxcoord_latch import kernel as maxcoord_latch
    from neuron_sim.runtime import conv as _conv
    kernel = maxcoord_latch.build()
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes == LatchResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    compiler = compiled.namespace() if request.param == 'trn2' else None
    launches = counter()

    def execute(data):
        count = len(data['xpos'])
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
            if compiler is None:
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'batch_{next(launches)}'
                folder.mkdir()
                neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        shapes = ((), (3,), (4,), (), (), (6,), (6,), (6, 6), (6,), (2, 3), (2, 3), ())
        result = []
        for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True):
            value = np.concatenate(parts).reshape(-1, *shape)[:count]
            if not shape:
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
                value = value.astype(bool)
            else:
                assert value.dtype == np.float32
            result.append(value)
        return LatchResult(*result)

    return execute


def _case(count):
    data = _inputs(np.float32, count)
    data.update(lock=np.ones(count, bool), valid=np.ones(count, bool), reset=np.zeros(count, bool),
                locked=np.zeros(count, bool), ref_pos=np.full((count, 3), np.nan, np.float32),
                ref_quat=np.full((count, 4), np.nan, np.float32))
    return data


def _kernel_check(actual, expected, data):
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-2, -1))
    keep = fixed | expected.no_response[:, None]
    held = expected.locked & ~expected.captured
    for name, value, target in zip(BINDING.writes, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if value.dtype == bool:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        if name in ('velocity', 'omega'):
            assert value[keep].tobytes() == data[name][keep].tobytes()
        if name in ('ref_pos', 'ref_quat'):
            assert value[held].tobytes() == data[name][held].tobytes()
        if name == 'impulse':
            assert value[expected.no_response].tobytes() == target[expected.no_response].tobytes()
        if name not in ('velocity', 'omega'):
            assert value[~expected.locked].tobytes() == target[~expected.locked].tobytes()
        assert np.isfinite(value).all()
        reference = target.astype(np.float64)
        ratio = np.abs(value - reference) / (LIMIT * (1 + np.abs(reference)))
        peak = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, peak, value[peak], target[peak])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('kind,count', [('capture', 1), ('offset', 7), ('fixed0', 7), ('fixed1', 7),
                                        ('release', 7), ('invalid', 7), ('reset', 7), ('open', 1),
                                        ('half_turn', 7), ('scaled', 7), ('rank', 7), ('cutoff', 129)])
def test_pair(launch, kind, count):
    data = _case(count)
    if kind.startswith('fixed'):
        end = int(kind[-1])
        data['inv_mass'][:, end] = 0
        data['inv_inertia'][:, end] = 0
        data['velocity'][:, end, 0] = -0.
    elif kind in ('release', 'invalid', 'reset', 'open'):
        data['locked'][:] = kind != 'open'
        data['lock'][:] = kind not in ('release', 'open')
        data['valid'][:] = kind != 'invalid'
        data['reset'][:] = kind == 'reset'
        if kind != 'reset':
            data['dt'][:] = 0
    elif kind in ('half_turn', 'scaled'):
        data['locked'][:] = True
        data['ref_pos'][:] = [.35, -.15, .2]
        data['ref_quat'][:] = [-2., 0., 0., 0.]
        if kind == 'half_turn':
            data['xquat'][:] = data['local_quat'][:] = [1, 0, 0, 0]
            data['xquat'][:, 1] = [0, 0, -1, 0]
            data['xquat'][0, 1] = [0, -.6, 0, .8]
    elif kind == 'rank':
        data['inv_inertia'][:] = 0
        data['inv_mass'][0] = 0
    elif kind == 'cutoff':
        data['xpos'][:] = data['local_pos'][:] = 0
        data['inv_mass'][:] = .5
        data['inv_inertia'][:] = .5 * np.eye(3)
        data['inv_inertia'][-1, :, 2, 2] = 3 * 2.**-23
        data['inv_inertia'][-2, :, 2, 2] = 2.**-17
    expected = run(**data)
    actual = launch(data)
    _kernel_check(actual, expected, data)
    if kind in ('capture', 'offset', 'fixed0', 'fixed1'):
        _verify(data, actual, [None] * count)
    if kind == 'cutoff':
        assert actual.no_response[-1] and not actual.no_response[-2]
        diagonal = expected.response.diagonal(axis1=1, axis2=2)
        np.testing.assert_array_equal(expected.response, diagonal[:, :, None] * np.eye(6))
        cutoff = 6 * np.finfo(np.float32).eps * diagonal.max(axis=1)
        near = diagonal.min(axis=1) < 64 * cutoff
        threshold = abs(diagonal.min(axis=1) - cutoff) < LIMIT * (1 + cutoff)
        assert near.mean() <= .02 and threshold.mean() <= .01
        for env in np.flatnonzero(near & ~expected.no_response):
            response = expected.response[env].astype(np.float64)
            impulse = actual.impulse[env].astype(np.float64)
            rhs = -expected.relative_velocity[env].astype(np.float64)
            bound = LIMIT * (abs(response) @ abs(impulse) + abs(rhs) + 1)
            ratio = abs(response @ impulse - rhs) / bound
            assert ratio.max() <= 1


@pytest.mark.simulator
@pytest.mark.compiled
def test_sequence(launch):
    count = 129
    data = _case(count)
    reference = data.copy()
    mass, inertia = data['inv_mass'], data['inv_inertia']
    for step in range(6):
        phase = np.arange(count) + step
        data.update(lock=phase % 5 != 3, valid=phase % 13 != 0, reset=phase % 17 == 0,
                    inv_mass=mass * np.float32(1 + step * .05), inv_inertia=inertia.copy())
        data['inv_inertia'][phase % 11 == 0] = 0
        data['inv_mass'][phase % 7 == 0, 0] = 0
        data['inv_inertia'][phase % 7 == 0, 0] = 0
        data['xpos'][:, 1, 0] += .035
        data['xquat'][:, 0] = np.roll(data['xquat'][:, 0], 1, axis=0)
        reference.update({name: data[name] for name in ('lock', 'valid', 'reset', 'inv_mass', 'inv_inertia')})
        for inputs in (data, reference):
            inputs['velocity'] = inputs['velocity'].copy()
            inputs['velocity'][:, 1, 2] -= .1
        expected = run(**reference)
        actual = launch(data)
        _kernel_check(actual, expected, data)
        for name in (*HISTORY, 'velocity', 'omega'):
            data[name] = getattr(actual, name)
            reference[name] = getattr(expected, name)
