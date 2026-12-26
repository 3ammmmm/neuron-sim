"""Independent scalar tracking recurrence and closed-form trajectories, and two independent execution levels
against the float32 reference recurrence.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_goal_motion.reference import pbd_goal_motion
from neuron_sim.pbd.boundary.pbd_goal_motion.reference import pbd_goal_motion as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, envs=1, substeps=1, iterations=1):
    rng = np.random.default_rng(210)

    def vectors(count):
        return rng.uniform(-0.25, 0.25, (envs, count, 3)).astype(dtype)

    poses = rng.uniform(-1, 1, (2, envs, 2, 7)).astype(dtype)
    poses[..., 3:] /= np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
    return dict(timestep=0.5 * substeps, position=vectors(5), velocity=vectors(5), acceleration=vectors(5),
                inv_mass=np.tile(np.array([1, 0.5, 0, 2, 1], dtype), (envs, 1)), reference=vectors(5),
                bindings=np.array([[0, 1], [1, 0], [0, 0], [2, 1], [3, 1]]),
                previous_pose=poses[0], current_pose=poses[1],
                weights=rng.choice([0.25, 0.5, 1], (envs, substeps, 5)).astype(dtype),
                compliance=rng.choice([0.125, 0.25, 0.5], (envs, 5, 3)).astype(dtype),
                valid=np.ones((envs, 5), bool), constraint_valid=np.ones((envs, 5), bool),
                iterations=iterations, substeps=substeps)


def _sample(before, after, fraction, offset):
    start, end = before.astype(float), after.astype(float)
    left = start[3:] / math.hypot(*start[3:])
    right = end[3:] / math.hypot(*end[3:])
    cosine = left @ right
    if cosine < 0:
        right = -right
    angle = math.acos(min(1, abs(cosine)))
    if angle == 0:
        quat = left
    else:
        quat = (math.sin((1 - fraction) * angle) * left + math.sin(fraction * angle) * right) / math.sin(angle)
    real, first, second, third = quat
    matrix = np.array([
        [1 - 2*(second**2 + third**2), 2*(first*second - real*third), 2*(first*third + real*second)],
        [2*(first*second + real*third), 1 - 2*(first**2 + third**2), 2*(second*third - real*first)],
        [2*(first*third - real*second), 2*(second*third + real*first), 1 - 2*(first**2 + second**2)],
    ])
    arm = matrix @ offset
    return start[:3] + fraction * (end[:3] - start[:3]) + arm, arm


def _scalar(timestep, position, velocity, acceleration, inv_mass, reference, bindings,
            previous_pose, current_pose, weights, compliance, valid, constraint_valid, iterations, substeps):
    step = position.dtype.type(timestep / substeps)
    pos, speed = position.copy(), velocity.copy()
    predicted = np.zeros_like(pos)
    target = np.zeros_like(reference)
    multiplier = np.zeros_like(reference)
    force = np.zeros_like(current_pose[..., :3])
    torque = np.zeros_like(force)
    for env in range(len(pos)):
        for sample in range(substeps):
            old = pos[env].copy()
            for node, mass_inv in enumerate(inv_mass[env]):
                for axis in range(3):
                    key = (env, node, axis)
                    if not valid[env, node]:
                        pos[key] = speed[key] = 0
                    elif not mass_inv:
                        speed[key] = 0
                    else:
                        speed[key] += step * acceleration[key]
                        pos[key] += step * speed[key]
            predicted[env] = pos[env]
            target[env] = 0
            arms = {}
            for row, (node, goal) in enumerate(bindings):
                if valid[env, node] and constraint_valid[env, row] and weights[env, sample, row]:
                    target[env, row], arms[row] = _sample(previous_pose[env, goal], current_pose[env, goal],
                                                         (sample + 1) / substeps, reference[env, row])
            for axis in range(3):
                accumulated = np.zeros(len(bindings), dtype=pos.dtype)
                for _ in range(iterations):
                    for row in arms:
                        node = bindings[row, 0]
                        mass_inv = inv_mass[env, node]
                        if not mass_inv:
                            continue
                        softness = compliance[env, row, axis] / weights[env, sample, row] / step**2
                        gap = target[env, row, axis] - pos[env, node, axis]
                        delta = (gap - softness * accumulated[row]) / (mass_inv + softness)
                        pos[env, node, axis] += delta * mass_inv
                        accumulated[row] += delta
                multiplier[env, :, axis] = accumulated
                for node in range(len(old)):
                    if valid[env, node] and inv_mass[env, node]:
                        speed[env, node, axis] = (pos[env, node, axis] - old[node, axis]) / step
        for row, arm in arms.items():
            goal = bindings[row, 1]
            load = -multiplier[env, row] / step**2
            force[env, goal] += load
            for axis in range(3):
                first, second = (axis + 1) % 3, (axis + 2) % 3
                torque[env, goal, axis] += arm[first] * load[second] - arm[second] * load[first]
    return predicted, pos, speed, target, multiplier, force, torque


def _reference_check(data):
    expected = _scalar(**data)
    actual = pbd_goal_motion(**data)
    dtype = data['position'].dtype
    for name, result, ref in zip(actual._fields, actual, expected, strict=True):
        assert result.dtype == dtype and result.shape == ref.shape
        ratio = np.abs(result.astype(float) - ref) / (16 * np.finfo(dtype).eps * (1 + np.abs(ref)))
        maximum = ratio.max(initial=0)
        assert maximum <= 1, name
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for result, ref in zip(actual[:3], expected[:3], strict=True):
        assert result[static].tobytes() == ref[static].tobytes()
    inactive = static[:, data['bindings'][:, 0]] | ~data['constraint_valid'] | (data['weights'][:, -1] == 0)
    assert actual.multiplier[inactive].tobytes() == expected[4][inactive].tobytes()
    return actual


@pytest.mark.parametrize('envs', [1, 7, 129])
@pytest.mark.parametrize('substeps,iterations', [(1, 1), (3, 4), (4, 0)])
def test_reference_shared_motion(dtype, envs, substeps, iterations):
    data = _case(dtype, envs, substeps, iterations)
    data['valid'][1::3, 3] = False
    data['constraint_valid'][2::4, 1] = False
    data['weights'][::3, 1::2, 2] = 0
    data['position'][:, 2, 0] = -0.0
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    _reference_check(data)


def _single(dtype, substeps):
    data = _case(dtype, substeps=substeps, iterations=3)
    for key in ('position', 'velocity', 'acceleration', 'reference', 'compliance'):
        data[key].fill(0)
    for key in ('previous_pose', 'current_pose'):
        data[key][:] = [0, 0, 0, 1, 0, 0, 0]
    data['constraint_valid'][:, 1:] = False
    data['weights'].fill(1)
    return data


@pytest.mark.parametrize('substeps', [2, 4])
def test_uniform_translation(dtype, substeps):
    data = _single(dtype, substeps)
    data['current_pose'][0, 1, :3] = [2, -4, 1]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.velocity[0, 0], np.array([2, -4, 1]) / data['timestep'])
    np.testing.assert_array_equal(result.reaction_force, 0)


def test_static_compliance(dtype):
    data = _single(dtype, 1)
    data['reference'][0, 0] = [1, 2, 4]
    data['compliance'][0, 0] = [0, 0.125, 0.375]
    data['weights'][0, 0, 0] = 0.5
    result = _reference_check(data)
    np.testing.assert_array_equal(result.position[0, 0], [1, 1, 1])
    np.testing.assert_array_equal(result.reaction_force[0, 1], [-4, -4, -4])
    np.testing.assert_array_equal(result.reaction_torque[0, 1], [8, -12, 4])


@pytest.mark.parametrize('timestep', [0.25, 1.5])
def test_antipodal_frames(dtype, timestep):
    data = _single(dtype, 2)
    data['timestep'] = timestep
    data['previous_pose'][0, 1, 3:] = [0, 0, 1, 0]
    data['current_pose'][0, 1, 3:] = [0, 0, -1, 0]
    data['reference'][0, 0] = [1, 2, 3]
    data['compliance'][0, 0] = [0.125, 0.25, 0.5]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.target[0, 0], [-1, 2, -3])


def test_release_keeps_velocity(dtype):
    data = _single(dtype, 3)
    data['current_pose'][0, 1, 0] = 3
    data['weights'][0, 1:, 0] = 0
    data['acceleration'][0, 0, 1] = 4
    result = _reference_check(data)
    np.testing.assert_array_equal(result.position[0, 0], [3, 3, 0])
    np.testing.assert_array_equal(result.velocity[0, 0], [2, 4, 0])
    for field in result[3:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('sign', [1, -1])
def test_rotation(dtype, sign):
    data = _single(dtype, 3)
    data['reference'][0, 0] = [0.5, 0, 0]
    data['current_pose'][0, 1, 3:] = np.array([1, 0, 0, 1]) * sign
    result = _reference_check(data)
    assert result.velocity[0, 0, 0] < 0 < result.velocity[0, 0, 1]


@pytest.mark.parametrize('empty', [True, False])
def test_no_goals(dtype, empty):
    data = _case(dtype, substeps=2)
    if empty:
        data['bindings'] = data['bindings'][:0]
        data['weights'] = data['weights'][..., :0]
        for key in ('compliance', 'reference', 'constraint_valid', 'previous_pose', 'current_pose'):
            data[key] = data[key][:, :0]
    else:
        data['constraint_valid'].fill(False)
        for key in ('previous_pose', 'current_pose', 'weights', 'compliance', 'reference'):
            data[key].fill(np.nan)
    _reference_check(data)


@pytest.mark.parametrize('key,value', [('timestep', 0), ('substeps', 0), ('iterations', -1),
                                       ('compliance', -1), ('weights', 1.5), ('current_pose', 0),
                                       ('inv_mass', np.inf), ('bindings', -1)])
def test_invalid(dtype, key, value):
    data = _case(dtype)
    if isinstance(data[key], np.ndarray):
        data[key].fill(value)
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_goal_motion(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_goal_motion import kernel as motion

    if request.param == 'compiler':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None, label='first'):
        expected = reference(**data)
        model, packed = motion.prepare(**data)
        if kernel is None:
            kernel = motion.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(kernel.batches(packed)):
            if request.param == 'compiler':
                folder = tmp_path / f'{label}-{index}'
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                result = kernel.simulate_batch(*args)
            assert len(result) == 9
            assert all(array.shape[:2] == (128, 1) for array in result)
            batches.append(result)
        assert len(batches) == (packed.nenv + 127) // 128
        arrays = [np.concatenate(parts)[:packed.nenv, 0] for parts in zip(*batches, strict=True)]
        actual = motion.GoalMotion(*(array[:, :ref.shape[1]] for array, ref in zip(arrays[:7], expected, strict=True)))
        _kernel_check(data, actual, expected)
        dynamic, active = _masks(data)
        for physical, mask in zip(arrays[7:], (dynamic, active), strict=True):
            assert physical.dtype == np.int32 and physical.shape[-1] == 1
            np.testing.assert_array_equal(physical[:, :mask.shape[1], 0], mask.astype(np.int32), strict=True)
        return actual, kernel

    return execute


def _masks(data):
    dynamic = data['valid'] & (data['inv_mass'] > 0)
    active = data['constraint_valid'] & data['valid'][:, data['bindings'][:, 0]] & (data['weights'][:, -1] > 0)
    return dynamic, active


def _kernel_check(data, actual, expected):
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == ref.shape and result.dtype == ref.dtype == np.float32
        ratio = abs(result.astype(float) - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))
        assert ratio.max(initial=0) <= 1, name
    dynamic, active = _masks(data)
    for result, ref in zip(actual[:3], expected[:3], strict=True):
        assert result[~dynamic].tobytes() == ref[~dynamic].tobytes()
    disabled = ~active | ~dynamic[:, data['bindings'][:, 0]]
    assert actual.multiplier[disabled].tobytes() == expected.multiplier[disabled].tobytes()
    assert actual.target[~active].tobytes() == expected.target[~active].tobytes()
    for goal in range(actual.reaction_force.shape[1]):
        silent = disabled[:, data['bindings'][:, 1] == goal].all(axis=1)
        for result, ref in zip(actual[-2:], expected[-2:], strict=True):
            assert result[silent, goal].tobytes() == ref[silent, goal].tobytes()


@pytest.mark.parametrize('envs', [1, 7, 129])
@pytest.mark.parametrize('steps,rounds', [(1, 1), (2, 3), (3, 2), (2, 0)])
def test_kernel_shared_motion(run, envs, steps, rounds):
    data = _case(np.float32, envs, steps, rounds)
    data['valid'][1::3, 3] = False
    data['constraint_valid'][2::4, 1] = False
    data['weights'][::3, 1::2, 2] = 0
    data['position'][:, 2, 0] = -0.
    data['current_pose'][::2, :, 3:] *= -2
    data['previous_pose'][1::2, :, 3:] *= .75
    data['acceleration'][~data['valid']] = np.nan
    data['inv_mass'][~data['valid']] = np.nan
    for array in data.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    run(data)


def test_release_inherits_rotating_velocity(run):
    data = _case(np.float32, 7, 3, 2)
    for name in ('position', 'velocity', 'acceleration', 'reference', 'compliance', 'previous_pose', 'current_pose'):
        data[name].fill(0)
    data['constraint_valid'][:, 1:] = False
    data['previous_pose'][:, :, 3] = 1
    data['current_pose'][:, :, 6] = 1
    data['reference'][:, 0, 0] = 1
    data['weights'][:, 1:, 0] = 0
    result, _ = run(data)
    np.testing.assert_allclose(result.position[:, 0, 0], 1.5, rtol=0, atol=16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(result.reaction_force, 0)


def test_rebind_frames(run):
    data = _case(np.float32, 129, 2, 2)
    first, kernel = run(data)
    data.update(position=first.position, velocity=first.velocity, timestep=.8,
                previous_pose=data['current_pose'], current_pose=data['previous_pose'].copy())
    data['current_pose'][-1, :, :3] += .375
    data['valid'][::2, 1] = False
    data['weights'][:, 0, 0] = 0
    second, _ = run(data, kernel, 'second')
    assert not np.array_equal(first.position[-1], second.position[-1])


@pytest.mark.parametrize('empty', [False, True])
def test_no_active_goals(run, empty):
    data = _case(np.float32, 7, 2, 1)
    data['constraint_valid'].fill(False)
    for name in ('previous_pose', 'current_pose', 'weights', 'reference', 'compliance'):
        data[name].fill(np.nan)
    if empty:
        data['bindings'] = data['bindings'][:0]
        data['weights'] = data['weights'][..., :0]
        for name in ('previous_pose', 'current_pose', 'reference', 'compliance', 'constraint_valid'):
            data[name] = data[name][:, :0]
    run(data)


def test_antipodal_translation(run):
    data = _case(np.float32, 7, 3, 1)
    data['current_pose'][..., 3:] = -data['previous_pose'][..., 3:]
    data['compliance'][:, 1] = 0
    result, _ = run(data)
    np.testing.assert_allclose(result.position[:, 1], result.target[:, 1], rtol=0, atol=16 * np.finfo(np.float32).eps)


def test_scaled_quaternion(run):
    data = _case(np.float32, 7, 2, 2)
    data['previous_pose'][..., 3:] *= 2.**-80
    data['current_pose'][..., 3:] *= 2.**80
    run(data)


@pytest.mark.simulator
def test_nki_public_entry():
    from neuron_sim.pbd.boundary.pbd_goal_motion import kernel as motion

    data = _case(np.float32, 129, 2, 3)
    _kernel_check(data, motion.pbd_goal_motion(**data), reference(**data))
    data['position'] = data['position'].astype(np.float64)
    with pytest.raises(TypeError):
        motion.pbd_goal_motion(**data)
