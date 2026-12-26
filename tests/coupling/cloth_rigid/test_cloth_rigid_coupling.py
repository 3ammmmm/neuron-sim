"""Scalar attachment sums and independent body-frame integration, then the kernel against the reference.

The kernel cases compare independent feedback trajectories, including every diagnostic tile.
The compiled cases compile and simulate every batch, including both sides of the tail perturbation.
"""

from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling as reference
from tests.support import compiled


def _scene(dtype, count=1):
    rng = np.random.default_rng(419)

    def vectors(size):
        return rng.uniform(-0.6, 0.6, (count, size, 3)).astype(dtype)

    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return dict(
        position=vectors(4), velocity=vectors(4), mass=np.array([1.1, 1.5, 2, 1], dtype),
        xpos=vectors(2), xquat=quat.astype(dtype), body_velocity=vectors(2), omega=vectors(2),
        body_mass=np.array([1.25, 2.3], dtype), inertia=np.diag(np.array([1.2, 1.6, 2], dtype)),
        bindings=np.array([[0, 1, 2, 0], [0, 1, 2, 1], [2, 1, 3, 0], [2, 1, 3, 1]]),
        weights=np.array([[.2, .3, .5], [0, .75, .25], [.5, .125, .375], [.1, .6, .3]], dtype),
        local_offset=vectors(4), stiffness=np.array([1.7, 0, 1.1, .9], dtype),
        damping=np.array([.2, .7, 0, .5], dtype), dt=rng.uniform(.02, .09, count).astype(dtype),
        active=np.ones((count, 4), bool), body_fixed=np.zeros((count, 2), bool),
        external_force=vectors(4), body_force=vectors(2), body_torque=vectors(2),
    )


def _state(result):
    return dict(position=result.cloth.position, velocity=result.cloth.velocity, xpos=result.rigid.xpos,
                xquat=result.rigid.xquat, body_velocity=result.rigid.velocity, omega=result.rigid.omega)


def _scalar_step(data):
    node = np.zeros_like(data['position'])
    force = np.zeros_like(data['xpos'])
    torque = np.zeros_like(force)
    target, speed, pull = (np.zeros_like(data['local_offset']) for _ in range(3))
    for env, row in zip(*np.nonzero(data['active']), strict=True):
        *nodes, body = data['bindings'][row]
        arm = np.empty(3)
        mujoco.mju_rotVecQuat(arm, data['local_offset'][env, row], data['xquat'][env, body])
        target[env, row] = data['xpos'][env, body] + arm
        speed[env, row] = data['body_velocity'][env, body] + np.cross(data['omega'][env, body], arm)
        weights = data['weights'][row]
        for axis in range(3):
            point = sum(weights[idx] * data['position'][env, vertex, axis] for idx, vertex in enumerate(nodes))
            rate = sum(weights[idx] * data['velocity'][env, vertex, axis] for idx, vertex in enumerate(nodes))
            value = (data['stiffness'][row] * (target[env, row, axis] - point)
                     + data['damping'][row] * (speed[env, row, axis] - rate))
            pull[env, row, axis] = value
            for idx, vertex in enumerate(nodes):
                node[env, vertex, axis] += weights[idx] * value
            force[env, body, axis] -= value
            torque[env, body, (axis + 1) % 3] -= arm[(axis + 2) % 3] * value
            torque[env, body, (axis + 2) % 3] += arm[(axis + 1) % 3] * value

    for env, step in enumerate(data['dt']):
        for vertex, mass in enumerate(data['mass']):
            total = node[env, vertex] + data['external_force'][env, vertex]
            data['velocity'][env, vertex] += step * total / mass
            data['position'][env, vertex] += step * data['velocity'][env, vertex]
        for body, mass in enumerate(data['body_mass']):
            key = env, body
            if data['body_fixed'][key]:
                continue
            data['body_velocity'][key] += step * (force[key] + data['body_force'][key]) / mass
            data['xpos'][key] += step * data['body_velocity'][key]
            quat = data['xquat'][key]
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, quat)
            rotation = matrix.reshape(3, 3)
            spin = rotation.T @ data['omega'][key]
            moment = rotation.T @ (torque[key] + data['body_torque'][key])
            principal = data['inertia'].diagonal()
            spin += step * (moment - np.cross(spin, principal * spin)) / principal
            data['omega'][key] = rotation @ spin
            mujoco.mju_quatIntegrate(quat, spin, step)
    return target, speed, pull, node, force, torque


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,connected', [(1, True), (7, True), (129, True), (7, False)])
def test_three_steps(dtype, count, connected):
    data = _scene(dtype, count)
    data['body_fixed'][1::2, 1] = True
    data['active'][2::3, 1] = False
    if not connected:
        data['active'].fill(False)
    reference = {name: value.astype(float) if value.dtype.kind == 'f' else value.copy()
                 for name, value in data.items()}
    worst = 0.0
    for _ in range(3):
        before = {name: value.copy() for name, value in data.items()}
        result = cloth_rigid_coupling(**data)
        for name, value in before.items():
            np.testing.assert_array_equal(data[name], value)
        loads = result.attachment
        actual = (result.target_position, result.target_velocity, loads.point_force, loads.node_force,
                  loads.anchor_force, loads.anchor_torque)
        expected = _scalar_step(reference)
        state = _state(result)
        for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
            fixed = data['body_fixed']
            np.testing.assert_array_equal(state[name][fixed], data[name][fixed])
        expected += tuple(reference[name] for name in state)
        for got, want in zip((*actual, *state.values()), expected, strict=True):
            assert got.dtype == dtype
            ratio = abs(got - want) / (16 * np.finfo(dtype).eps * (1 + abs(want)))
            assert np.all(ratio <= 1), ratio.max()
            worst = max(worst, ratio.max())
        data.update(state)


def _couple(dtype):
    data = _scene(dtype)
    for name in ('velocity', 'xpos', 'omega', 'body_velocity', 'external_force', 'body_force', 'body_torque'):
        data[name].fill(0)
    data['xquat'][:] = [1, 0, 0, 0]
    data['position'][0, :3] = [[1, 1, 0], [-1, -1, 0], [0, 0, 1]]
    data.update(bindings=np.array([[0, 1, 2, 0], [0, 1, 2, 0]]), weights=np.eye(3, dtype=dtype)[:2],
                local_offset=np.array([[1, 0, 0], [-1, 0, 0]], dtype), stiffness=2, damping=1,
                dt=dtype(.125), active=True)
    return data


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pure_couple(dtype):
    result = cloth_rigid_coupling(**_couple(dtype))
    np.testing.assert_array_equal(result.attachment.node_force[0], [[0, -2, 0], [0, 2, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.attachment.anchor_force, 0)
    np.testing.assert_array_equal(result.attachment.anchor_torque[0], [[0, 0, 4], [0, 0, 0]])
    np.testing.assert_allclose(result.rigid.omega[0, 0], [0, 0, .25], atol=16 * np.finfo(dtype).eps, rtol=0)
    np.testing.assert_array_equal(result.rigid.xpos, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_feedback_from_rest(dtype):
    data = _couple(dtype)
    first = cloth_rigid_coupling(**data)
    data.update(_state(first))
    second = cloth_rigid_coupling(**data)
    angle = .125 * .25
    arm = np.array([np.cos(angle), np.sin(angle), 0])
    speed = .25 * np.array([-arm[1], arm[0], 0])
    for got, want in ((second.target_position, arm), (second.target_velocity, speed)):
        np.testing.assert_allclose(got[0], [want, -want], atol=16 * np.finfo(dtype).eps, rtol=0)
    assert not np.array_equal(first.target_position, second.target_position)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_support(dtype):
    data = _couple(dtype)
    data['bindings'][1, 3] = 1
    data['body_fixed'][0, 1] = True
    data['body_mass'][1] = 0
    result = cloth_rigid_coupling(**data)
    loads = result.attachment
    np.testing.assert_array_equal(loads.anchor_force[0], [[0, 2, 0], [0, -2, 0]])
    np.testing.assert_array_equal(loads.anchor_torque[0], [[0, 0, 2], [0, 0, 2]])
    np.testing.assert_array_equal(loads.node_force.sum(axis=1) + loads.anchor_force.sum(axis=1), 0)
    np.testing.assert_array_equal(np.cross(data['position'], loads.node_force).sum(axis=1)
                                  + loads.anchor_torque.sum(axis=1), 0)
    for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
        np.testing.assert_array_equal(_state(result)[name][0, 1], data[name][0, 1])
    assert result.rigid.velocity[0, 0, 1] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_partial_release(dtype):
    data = _couple(dtype)
    data['bindings'][1, 3] = 1
    first = cloth_rigid_coupling(**data)
    data.update(_state(first), active=[True, False])
    result = cloth_rigid_coupling(**data)
    loads = result.attachment
    assert np.any(loads.node_force[0, 0])
    np.testing.assert_array_equal(loads.node_force[0, 1:], 0)
    np.testing.assert_array_equal(loads.anchor_force[0, 1], 0)
    np.testing.assert_array_equal(loads.anchor_torque[0, 1], 0)
    np.testing.assert_array_equal(loads.node_force[0, 0], -loads.anchor_force[0, 0])
    np.testing.assert_array_equal(result.rigid.velocity[0, 1], data['body_velocity'][0, 1])
    drift = data['xpos'][0, 1] + data['dt'] * data['body_velocity'][0, 1]
    np.testing.assert_array_equal(result.rigid.xpos[0, 1], drift)
    momentum = (result.cloth.velocity.astype(float) * data['mass'][None, :, None]).sum(axis=1)
    momentum += (result.rigid.velocity.astype(float) * data['body_mass'][None, :, None]).sum(axis=1)
    np.testing.assert_allclose(momentum, 0, atol=16 * np.finfo(dtype).eps, rtol=0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [False, True])
def test_release(dtype, empty):
    data = _couple(dtype)
    first = cloth_rigid_coupling(**data)
    data.update(_state(first))
    if empty:
        for name in ('bindings', 'weights', 'local_offset'):
            data[name] = data[name][:0]
    else:
        data['active'] = False
    result = cloth_rigid_coupling(**data)
    for field in (*result.attachment, result.target_position, result.target_velocity, result.cloth.total_force):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.cloth.velocity, data['velocity'])
    np.testing.assert_array_equal(result.cloth.position, data['position'] + data['dt'] * data['velocity'])
    np.testing.assert_array_equal(result.rigid.omega, data['omega'])
    np.testing.assert_array_equal(result.rigid.velocity, 0)
    np.testing.assert_allclose(result.rigid.xquat[0, 0], [np.cos(.03125), 0, 0, np.sin(.03125)],
                               atol=16 * np.finfo(dtype).eps, rtol=0)


CASES = ('couple', 'supports', 'release', 'empty', 'shared', 'tail_spin')
LIMIT = 16 * np.finfo(np.float32).eps


def _fields(result):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel

    values = (*result[:2], *result.attachment, *result.cloth, *result.rigid)
    return dict(zip(kernel.BINDING.writes, values, strict=True))


def _exact(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _check(actual, expected, data, frame):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel

    got, want = _fields(actual), _fields(expected)
    assert len(got) == 19
    for name, value in got.items():
        target = want[name]
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        if not value.size:
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        error = abs(value.astype(float) - target)
        ratio = error / (LIMIT * (1 + abs(target.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, frame, worst, ratio.max())
    inactive = ~np.broadcast_to(data['active'], actual.target_position.shape[:2])
    for name in kernel.BINDING.writes[:5]:
        _exact(got[name][inactive], want[name][inactive])
    fixed = np.broadcast_to(data.get('fixed', False), data['position'].shape[:2])
    _exact(actual.cloth.position[fixed], data['position'][fixed])
    _exact(actual.cloth.velocity[fixed], np.zeros_like(data['velocity'][fixed]))
    _exact(actual.cloth.reaction[~fixed], want['reaction'][~fixed])
    locked = data['body_fixed'] | (data['body_mass'] == 0)
    for name in ('body_velocity', 'omega', 'xpos', 'xquat'):
        _exact(got[name][locked], data[name][locked])
    for name in ('inv_inertia', 'inv_mass'):
        _exact(got[name][locked], want[name][locked])


def _trajectory(data, steps, launch, release=False):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel

    device, numpy_ref = data.copy(), data.copy()
    history = []
    for frame in range(steps):
        if release and frame == 1:
            mask = data['active'].copy()
            mask[:, 1::2] = False
            mask[::2] = False
            device['active'] = numpy_ref['active'] = mask
        actual = kernel.cloth_rigid_coupling(**device, launch=launch)
        expected = reference(**numpy_ref)
        _check(actual, expected, device, frame)
        history.append(actual)
        device.update(_state(actual))
        numpy_ref.update(_state(expected))
    return history


def _tail_spin(launch):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel

    data = _scene(np.float32, 129)
    data['weights'][:] = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    baseline = _trajectory(data, 2, launch)
    data['omega'][-1, 0, 2] += 1
    changed = _trajectory(data, 2, launch)
    for before, after in zip(baseline, changed, strict=True):
        original, modified = _fields(before), _fields(after)
        for name in original:
            _exact(original[name][:-1], modified[name][:-1])
        for name in ('anchor_force', 'anchor_torque', *kernel.BINDING.writes[12:]):
            _exact(original[name][-1, 1], modified[name][-1, 1])
        for name in kernel.BINDING.writes[:5]:
            _exact(original[name][-1, 1::2], modified[name][-1, 1::2])
    _exact(baseline[0].target_position, changed[0].target_position)
    assert np.any(baseline[0].target_velocity[-1, 0] != changed[0].target_velocity[-1, 0])
    assert np.any(baseline[1].target_position[-1, 0] != changed[1].target_position[-1, 0])
    for name in ('point_force', 'node_force', 'anchor_force', 'anchor_torque'):
        assert np.any(_fields(baseline[1])[name][-1] != _fields(changed[1])[name][-1]), name


def exercise(case, execute):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel

    launches = []

    def launch(program, *args):
        assert program.writes == kernel.BINDING.writes and program.sbuf_peak <= 212984
        outputs = execute(program, *args)
        assert len(outputs) == 19 and all(value.dtype == np.float32 for value in outputs)
        launches.append(program.segment)
        return outputs

    if case == 'tail_spin':
        _tail_spin(launch)
        assert len(launches) == 8
        return
    if case == 'couple':
        first, second = _trajectory(_couple(np.float32), 2, launch)
        np.testing.assert_array_equal(first.attachment.anchor_force, 0)
        np.testing.assert_array_equal(first.attachment.anchor_torque[0, 0], [0, 0, 4])
        assert np.any(first.target_position != second.target_position)
        assert np.any(first.attachment.point_force != second.attachment.point_force)
        assert len(launches) == 2
        return
    count = 129 if case == 'shared' else 7
    data = _scene(np.float32, count)
    data['active'][2::3, 1] = False
    data['body_fixed'][1::2, 1] = True
    if case == 'supports':
        data['fixed'] = [True, False, False, True]
        data['body_mass'][0] = 0
    if case == 'empty':
        for name in ('bindings', 'weights', 'stiffness', 'damping'):
            data[name] = data[name][:0]
        data['local_offset'] = data['local_offset'][:, :0]
        data['active'] = data['active'][:, :0]
    steps = 3 if case in ('release', 'shared') else 1
    results = _trajectory(data, steps, launch, release=case == 'release')
    assert len(launches) == steps * ((count + 127) // 128)
    if case == 'supports':
        assert np.any(results[0].attachment.anchor_torque[:, 0])
        assert np.any(results[0].cloth.reaction[:, 0])
    if case == 'release':
        for result in results[1:]:
            np.testing.assert_array_equal(result.attachment.anchor_force[:, 1], 0)
            np.testing.assert_array_equal(result.attachment.node_force[::2], 0)
            assert np.any(result.attachment.node_force[1::2])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulate(case):
    exercise(case, lambda program, *args: program.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compile(case, tmp_path):
    compiler = compiled.namespace()
    batches = count()

    def launch(program, *args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return outputs

    exercise(case, launch)
