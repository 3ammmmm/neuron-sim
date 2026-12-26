"""Closed-form endpoint loads and independent scalar replay of two chains, then the kernel against the reference.

The kernel cases follow independent device and reference trajectories, including the physical tail, and
recompile and execute the lowered trn2 program on each physical batch.
"""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def pair(dtype):
    points = np.array([[[0, 1, 0], [2, 1, 0]]], dtype=dtype)
    zero = np.zeros_like(points)
    return dict(position=points, velocity=zero.copy(), inv_mass=2, edges=np.array([[0, 1]]),
                rest_length=1, stiffness=2, damping=1, rest_position=points.copy(), bending_stiffness=0,
                external_force=0, body_id=[0, -1], anchor=[0, 1, 0], xpos=points - np.array([0, 1, 0], dtype),
                xquat=np.array([[[1, 0, 0, 0]] * 2], dtype), body_velocity=zero.copy(), omega=zero.copy(),
                mass=np.array([2, 4], dtype), inertia=np.diag([2, 3, 4]).astype(dtype), force=zero.copy(),
                torque=zero.copy(), gravity=0, dt=0.125)


def test_moving_anchor_damping(dtype):
    data = pair(dtype)
    data['position'][0, 0] = 20
    data['velocity'][0, 0] = -30
    data['body_velocity'][0, 0, 0] = 1
    data['omega'][0, 0, 2] = 3
    result = cable_rigid_coupling.run(**data)
    np.testing.assert_array_equal(result.cable.tension, [[4]])
    np.testing.assert_array_equal(result.cable.velocity[0, 1], [-1, 0, 0])
    np.testing.assert_array_equal(result.cable.position[0, 1], [1.875, 1, 0])
    np.testing.assert_array_equal(result.body.velocity[0, 0], [1.25, 0, 0])


def test_eccentric_torque(dtype):
    result = cable_rigid_coupling.run(**pair(dtype))
    np.testing.assert_array_equal(result.body_torque, [[[0, 0, -2], [0, 0, 0]]])
    np.testing.assert_array_equal(result.body.omega[0, 0], [0, 0, -0.0625])
    assert result.cable.velocity[0, 0, 0] > result.body.velocity[0, 0, 0]


def test_shared_body_impulse_balance(dtype):
    data = pair(dtype)
    points = np.array([[[0, 1, 0], [2, 1, 0], [0, -1, 0], [0, -1, 3]]], dtype)
    data.update(position=points, velocity=np.zeros_like(points), rest_position=points,
                edges=np.array([[0, 1], [2, 3]]), body_id=[0, -1, 0, -1], anchor=points)
    result = cable_rigid_coupling.run(**data)
    np.testing.assert_array_equal(result.body_force[0, 0], [2, 0, 4])
    np.testing.assert_array_equal(result.body_torque[0, 0], [-4, 0, -2])
    momentum = result.cable.velocity[0, 1::2] / data['inv_mass']
    angular = np.cross(points[0, 1::2], momentum)
    np.testing.assert_array_equal(momentum.sum(axis=0) + data['mass'][0] * result.body.velocity[0, 0], 0)
    residual = angular.sum(axis=0) + data['inertia'] @ result.body.omega[0, 0]
    scale = abs(angular).sum(axis=0) + abs(np.array([-4, 0, -2]) * data['dt'])
    assert np.all(abs(residual) <= 16 * np.finfo(dtype).eps * (1 + scale))


def test_invalid_endpoint(dtype):
    data = pair(dtype)
    data.update(node_valid=[False, True], external_force=[[1, 2, 3], [0, 0, 0]])
    data['position'][0, 0] = 9
    result = cable_rigid_coupling.run(**data)
    np.testing.assert_array_equal(result.cable.position, data['position'])
    np.testing.assert_array_equal(result.cable.node_force, 0)
    np.testing.assert_array_equal(result.body_force, 0)
    np.testing.assert_array_equal(result.body_torque, 0)


def test_invalid_owner(dtype):
    data = mixed(dtype, 1)
    for owner in (-2, 2, 0.5):
        data['body_id'] = owner
        with pytest.raises(ValueError, match='body indices'):
            cable_rigid_coupling.run(**data)
    data['body_id'] = [-1, 0, -1, -1, -1]
    with pytest.raises(ValueError, match='chain ends'):
        cable_rigid_coupling.run(**data)


def test_bound_not_integrated(dtype, monkeypatch):
    advance = cable_node_step.run
    calls = []

    def observe(position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed):
        result = advance(position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed)
        calls.append(result.active)
        return result

    monkeypatch.setattr(cable_node_step, 'run', observe)
    result = cable_rigid_coupling.run(**pair(dtype))
    np.testing.assert_array_equal(calls, [[[False, True]]])
    np.testing.assert_array_equal(result.cable.reaction, [[[-2, 0, 0], [0, 0, 0]]])


@pytest.mark.parametrize('support', ['dynamic', 'fixed', 'massless'])
def test_two_bodies(dtype, support):
    data = pair(dtype)
    data.update(body_id=[0, 1], body_fixed=[False, support == 'fixed'])
    if support == 'massless':
        data['mass'][1] = 0
    result = cable_rigid_coupling.run(**data)
    np.testing.assert_array_equal(result.body_force, [[[2, 0, 0], [-2, 0, 0]]])
    np.testing.assert_array_equal(result.body_torque, [[[0, 0, -2], [0, 0, 2]]])
    np.testing.assert_array_equal(result.cable.reaction, -result.body_force)
    if support == 'dynamic':
        np.testing.assert_array_equal(result.body.velocity[0, 1], [-0.0625, 0, 0])
    else:
        for field in ('xpos', 'xquat', 'omega'):
            np.testing.assert_array_equal(getattr(result.body, field)[0, 1], data[field][0, 1])
        np.testing.assert_array_equal(result.cable.position[0, 1], data['position'][0, 1])
        np.testing.assert_array_equal(result.cable.velocity[0, 1], 0)


@pytest.mark.parametrize('mode', ['same_body', 'rest', 'disabled', 'unbound'])
def test_balance(dtype, mode):
    data = pair(dtype)
    if mode == 'same_body':
        data.update(body_id=[0, 0], anchor=data['position'].copy())
    elif mode == 'rest':
        data.update(rest_length=2)
    elif mode == 'disabled':
        data.update(edge_valid=False)
    else:
        data.update(body_id=-1, fixed=[True, True])
    result = cable_rigid_coupling.run(**data)
    np.testing.assert_array_equal(result.cable.tension, [[2 if mode in ('same_body', 'unbound') else 0]])
    for field in (result.body_force, result.body_torque, result.body.velocity, result.body.omega,
                  result.cable.velocity):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.cable.position, data['position'])
    np.testing.assert_array_equal(result.body.xpos, data['xpos'])
    np.testing.assert_array_equal(result.body.xquat, data['xquat'])


def mixed(dtype, count):
    rng = np.random.default_rng(5005)

    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], count, axis=0)

    def noise(size):
        return rng.uniform(-0.15, 0.15, (count, size, 3)).astype(dtype)

    env = np.arange(count)
    owners = np.tile([0, -1, 1, 0, -1], (count, 1))
    owners[env % 4 == 1, 2] = 0
    owners[env % 4 == 2, 0] = -1
    owners[env % 4 == 3, 4] = 1
    quat = batch([[1, 0, 0, 0], [1, 0, 0, 0]])
    quat[..., 1:] = noise(2)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    fixed = np.zeros_like(owners, dtype=bool)
    fixed[:, 1] = env % 6 == 1
    return dict(position=batch([[0, 0, 0], [1, 0.6, 0], [2, 0, 0], [0, -1, 0], [2, -1, 0]]) + noise(5),
                velocity=noise(5), inv_mass=np.array([2, 1, 1, 1, 0.5], dtype),
                edges=np.array([[0, 1], [1, 2], [3, 4]]), rest_length=np.array([1, 0.9, 1.5], dtype),
                stiffness=np.array([1, 1.5, 0.5], dtype), damping=np.array([0.5, 0.25, 1], dtype),
                rest_position=batch([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, -1, 0], [1, -1, 0]]),
                bending_stiffness=0.25, external_force=noise(5), body_id=owners,
                anchor=np.array([[0, 0.2, 0], [0, 0, 0], [0, -0.2, 0.2], [0, -1, 0], [0, -1, 0]], dtype),
                xpos=batch([[0, 0, 0], [2, 0, 0]]) + noise(2), xquat=quat, body_velocity=noise(2),
                omega=noise(2), mass=np.array([1.5, 2], dtype), inertia=np.diag([1, 1.5, 2]).astype(dtype),
                force=noise(2), torque=noise(2), gravity=batch([0, 0, -1]),
                dt=np.linspace(0.01, 0.03, count, dtype=dtype), fixed=fixed,
                body_fixed=np.column_stack((env % 7 == 5, env % 5 == 2)))


def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def reference(data):
    state = {key: value.astype(float) for key, value in data.items()
             if isinstance(value, np.ndarray) and value.dtype.kind == 'f'}
    points, speeds = state['position'], state['velocity']
    centers, quats = state['xpos'], state['xquat']
    linear, spin = state['body_velocity'], state['omega']
    loads = state['external_force'].copy()
    tension = np.zeros((len(points), 3))
    forces, moments = np.zeros_like(centers), np.zeros_like(centers)
    scales = dict(tension=np.zeros_like(tension), node_force=abs(loads), body_force=forces.copy(),
                  body_torque=moments.copy())

    def attach(env):
        for node, owner in enumerate(data['body_id'][env]):
            if owner >= 0:
                arm = rotation(quats[env, owner]) @ state['anchor'][node]
                points[env, node] = centers[env, owner] + arm
                speeds[env, node] = linear[env, owner] + np.cross(spin[env, owner], arm)

    for env, step in enumerate(state['dt']):
        owners = data['body_id'][env]
        attach(env)
        directions, lengths = [], []
        for edge, (start, end) in enumerate(data['edges']):
            delta = points[env, end] - points[env, start]
            length = np.linalg.norm(delta)
            direction = delta / length
            directions.append(direction)
            lengths.append(length)
            spring = state['stiffness'][edge] * (length - state['rest_length'][edge])
            damper = state['damping'][edge] * (direction @ (speeds[env, end] - speeds[env, start]))
            tension[env, edge] = spring + damper
            scales['tension'][env, edge] = abs(spring) + abs(damper)
            for node, sign in ((start, 1), (end, -1)):
                loads[env, node] += sign * tension[env, edge] * direction
                scales['node_force'][env, node] += scales['tension'][env, edge] * abs(direction)
        before, after = directions[:2]
        cosine = before @ after
        left = data['bending_stiffness'] * (cosine * before - after) / lengths[0]
        right = data['bending_stiffness'] * (before - cosine * after) / lengths[1]
        bend = np.array([left, -left - right, right])
        loads[env, :3] += bend
        scales['node_force'][env, :3] += abs(bend)
        for node, owner in enumerate(owners):
            if owner >= 0:
                arm = points[env, node] - centers[env, owner]
                moment = np.cross(arm, loads[env, node])
                forces[env, owner] += loads[env, node]
                moments[env, owner] += moment
                scales['body_force'][env, owner] += abs(loads[env, node])
                scales['body_torque'][env, owner] += abs(moment)
            elif not data['fixed'][env, node]:
                speeds[env, node] += step * state['inv_mass'][node] * loads[env, node]
                points[env, node] += step * speeds[env, node]
        for body in range(2):
            index = env, body
            if data['body_fixed'][index]:
                continue
            total = forces[index] + state['force'][index]
            linear[index] += step * (state['gravity'][env] + total / state['mass'][body])
            centers[index] += step * linear[index]
            matrix = rotation(quats[index])
            local = matrix.T @ spin[index]
            torque = matrix.T @ (moments[index] + state['torque'][index])
            inertia = state['inertia']
            spin[index] += step * matrix @ np.linalg.solve(inertia, torque - np.cross(local, inertia @ local))
            mujoco.mju_quatIntegrate(quats[index], matrix.T @ spin[index], step)
        attach(env)
    supported = (data['body_id'] >= 0) | data['fixed']
    scales['reaction'] = np.where(supported[..., None], scales['node_force'], 0)
    state.update(tension=tension, node_force=loads, reaction=np.where(supported[..., None], -loads, 0),
                 body_force=forces, body_torque=moments)
    return state, scales


@pytest.mark.parametrize('count', [1, 7, 129])
def test_three_steps(dtype, count):
    data = mixed(dtype, count)
    worst = {}
    for frame in range(1, 4):
        expected, scales = reference(data)
        original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = cable_rigid_coupling.run(**data)
        for key, value in original.items():
            np.testing.assert_array_equal(data[key], value)
        motion = result.body
        states = dict(position=result.cable.position, velocity=result.cable.velocity, xpos=motion.xpos,
                      xquat=motion.xquat, body_velocity=motion.velocity, omega=motion.omega)
        fields = dict(result.cable._asdict(), body_force=result.body_force, body_torque=result.body_torque)
        fields.update(states)
        for name, actual in fields.items():
            target = expected[name]
            assert actual.dtype == dtype and actual.shape == target.shape
            scale = scales.get(name, abs(target))
            bound = 16 * float(np.finfo(dtype).eps) * (scale + 1) * (frame if name in scales else 1)
            ratio = np.max(abs(actual.astype(float) - target) / bound)
            assert ratio <= 1, (frame, name, ratio)
            worst[name] = max(worst.get(name, 0), float(ratio))
        for name, actual in states.items():
            mask = data['fixed'] if name in ('position', 'velocity') else data['body_fixed']
            np.testing.assert_array_equal(actual[mask], data[name][mask])
        bound_nodes = data['body_id'] >= 0
        np.testing.assert_array_equal(result.cable.reaction[bound_nodes], -result.cable.node_force[bound_nodes])
        data.update(states)


CASES = ('same', 'distinct', 'shared', 'supports', 'invalid', 'moving', 'mixed', 'bad', 'isolated')


def _sample(case):
    if case in ('mixed', 'bad', 'shared'):
        data = mixed(np.float32, {'mixed': 129, 'bad': 7, 'shared': 1}[case])
        if case == 'bad':
            data['external_force'][3, 0, 1] = np.nan
            data['external_force'][5, 4, 2] = np.inf
        if case == 'mixed':
            data['edge_valid'] = np.ones((129, 3), bool)
            data['edge_valid'][1::8, 1] = False
            data['hinge_valid'] = np.ones((129, 5), bool)
            data['hinge_valid'][2::7, 1] = False
            data['node_valid'] = np.ones((129, 5), bool)
            data['node_valid'][4::9, 0] = False
            data['fixed'][::3, 0] = True
        return data
    data = pair(np.float32)
    if case == 'same':
        data.update(body_id=[0, 0], anchor=data['position'].copy(), external_force=[[1, 0, 0], [0, 0, 2]])
    elif case == 'distinct':
        data.update(body_id=[0, 1], fixed=[True, False])
    elif case == 'supports':
        data.update(body_id=[0, 1], body_fixed=[False, True])
        data['mass'][0] = 0
        data['omega'][0, 1, 2] = 0.25
    elif case == 'invalid':
        data.update(node_valid=[False, True], external_force=[[8, 0, 3], [2, 1, 0]], fixed=[False, True])
        data['position'][0, 0] = 9
    elif case == 'moving':
        data['position'][0, 0] = 20
        data['velocity'][0, 0] = -30
        data['body_velocity'][0, 0, 0] = 1
        data['omega'][0, 0, 2] = 3
    elif case == 'isolated':
        data.update(edges=np.empty((0, 2), int), body_id=-1, external_force=[1, 0, 0])
    return data


def _fields(result):
    yield from (('cable.' + name, value) for name, value in result.cable._asdict().items())
    yield 'body_force', result.body_force
    yield 'body_torque', result.body_torque
    yield from (('body.' + name, value) for name, value in result.body._asdict().items())


def _compare(actual, expected, label):
    worst = (-1., '')
    for (name, value), (key, target) in zip(_fields(actual), _fields(expected), strict=True):
        assert name == key and value.shape == target.shape and value.dtype == target.dtype == np.float32
        for classification in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classification(value), classification(target), err_msg=label + name)
        finite = np.isfinite(target)
        if not finite.any():
            continue
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        error = abs(value[finite] - reference)
        ratio[finite] = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        detail = f'{name} index={index} actual={value[index]} expected={target[index]}'
        worst = max(worst, (float(ratio[index]), detail))
        assert ratio[index] <= 1, (label, detail, ratio[index])


def _constraints(data, actual):
    bound = data.node_valid & (data.body_id >= 0)
    pinned = data.node_valid & (bound | data.fixed | (data.inv_mass == 0))
    unchanged = ~data.node_valid | (pinned & ~bound)
    cable = actual.cable
    np.testing.assert_array_equal(cable.reaction, np.where(pinned[..., None], -cable.node_force, 0))
    np.testing.assert_array_equal(cable.node_force[~data.node_valid], 0)
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(cable, name)[unchanged].view(np.uint32),
                                      getattr(data, name)[unchanged].view(np.uint32))
    supports = data.body_fixed | (data.mass == 0)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        source = getattr(data, 'body_velocity' if name == 'velocity' else name)
        np.testing.assert_array_equal(getattr(actual.body, name)[supports].view(np.uint32),
                                      source[supports].view(np.uint32))
    for name in ('inv_mass', 'inv_inertia'):
        np.testing.assert_array_equal(getattr(actual.body, name)[supports].view(np.uint32), 0)


def _advance(inputs, result, frame):
    inputs.update(position=result.cable.position, velocity=result.cable.velocity, xpos=result.body.xpos,
                  xquat=result.body.xquat, body_velocity=result.body.velocity,
                  omega=result.body.omega + np.array([0.02, -0.03, 0.05], np.float32) * frame,
                  external_force=np.asarray(inputs['external_force'], np.float32) + np.float32(0.07 * frame),
                  force=inputs['force'] - np.float32(0.03 * frame), torque=inputs['torque'] + np.float32(0.04))


def exercise(case, execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import kernel as device

    inputs = _sample(case)
    reference = inputs.copy()
    kernel = device.build(inputs['edges'], inputs['position'].shape[1], inputs['xpos'].shape[1])
    frames = 3 if case in ('mixed', 'moving', 'distinct') else 1
    for frame in range(1, frames + 1):
        expected = numpy_ref.run(**reference)
        data = device.pack(**inputs)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('simulator called reference')):
            actual = device.unpack(execute(kernel, data))
        _compare(actual, expected, f'{case} frame={frame}')
        _constraints(data, actual)
        if case == 'bad':
            assert np.isnan(actual.body_force[3, 0, 1])
            for _, values in _fields(actual):
                assert np.isfinite(values[[0, 1, 2, 4, 6]]).all()
        if frame < frames:
            _advance(inputs, actual, frame)
            _advance(reference, expected, frame)


def simulate(kernel, data):
    import nki

    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulated:
        result = kernel.simulate(data)
    assert simulated.call_count == (data.nenv + 127) // 128
    assert all(call.args == (kernel.function,) for call in simulated.call_args_list)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulate(case):
    exercise(case, simulate)


@pytest.mark.simulator
def test_invalid_owners():
    from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import kernel as device

    inputs = mixed(np.float32, 1)
    for owner in (-2, 2, 0.5):
        with pytest.raises(ValueError, match='body indices'):
            device.pack(**dict(inputs, body_id=owner))
    with pytest.raises(ValueError, match='chain ends'):
        device.pack(**dict(inputs, body_id=[-1, 0, -1, -1, -1]))


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'field'), [('moving', 'cable.reaction'), ('distinct', 'cable.node_force')])
def test_detect_wrong_binding(monkeypatch, case, field):
    from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import kernel as device

    original = device._owners

    def faulty_owners(cx, ends, nbody):
        masks = original(cx, ends, nbody)
        if case == 'distinct':
            return masks[::-1]
        fixed = cx.fields['fixed']
        cx.issue('fill', fixed, fixed, 0)
        return masks

    monkeypatch.setattr(device, '_owners', faulty_owners)
    with pytest.raises(AssertionError, match=field):
        exercise(case, simulate)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    launches = count(1)

    def execute(kernel, data):
        parts = {name: [] for name in kernel.output_names}
        for args in kernel.batches(data):
            launch = next(launches)
            folder = tmp_path / str(launch)
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = compiled.instruction_counts(folder)
            assert Path(neff).stat().st_size > 0 and counts
            for name, output in zip(kernel.output_names, outputs, strict=True):
                shape = getattr(data, name).shape[1:]
                assert output.dtype == np.float32 and output.shape[:2] == (128, kernel.G)
                parts[name].append(output.reshape(128 * kernel.G, *shape))
        for name in set(kernel.writes) - parts.keys():
            assert getattr(data, name).size == 0
        assert all(len(rows) == (data.nenv + 127) // 128 for rows in parts.values())
        return data.replace(**{name: np.concatenate(rows)[:data.nenv] for name, rows in parts.items()})

    exercise(case, execute)
