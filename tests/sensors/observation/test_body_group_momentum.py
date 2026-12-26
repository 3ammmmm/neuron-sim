"""Independent per-body sums and closed-form rigid motions.

Identical group-momentum cases through NKI and the compiled trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.body_group_momentum.reference import body_group_momentum
from neuron_sim.sensors.observation.body_group_momentum.reference import body_group_momentum as kernel_reference
from tests.support import compiled


def _matvec(matrix, vector):
    return np.einsum('...ij,...j->...i', matrix, vector)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def sample(dtype, nenv, shared):
    rng = np.random.default_rng(832 + nenv)
    shape = (nenv, 6, 3)
    position, velocity, omega = rng.normal(size=(3, *shape)).astype(dtype)
    rotation, _ = np.linalg.qr(rng.normal(size=(*shape, 3)))
    rotation[..., 0] *= np.linalg.det(rotation)[..., None]
    mass = rng.uniform(0.25, 2, size=shape[:2])
    mass[:, 0] = 0
    points = rng.normal(size=(*shape, 3)) * 0.25
    second = points @ points.swapaxes(-1, -2)
    inertia = mass[..., None, None] * (np.trace(second, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - second)
    groups = rng.random((nenv, 5, 6)) < 0.5
    groups[:, 0] = False
    groups[:, 1] = [True, False, False, False, False, False]
    groups[:, 2] = True
    groups[:, 3, 2:4] = True
    if shared:
        mass, inertia, groups = mass[0], inertia[0], groups[0]
    return mass.astype(dtype), inertia.astype(dtype), position, rotation.astype(dtype), velocity, omega, groups


def reference(inputs, origin):
    mass, inertia, position, rotation, velocity, omega = (array.astype(float) for array in inputs[:-1])
    nenv, nbody, _ = position.shape
    mass = np.broadcast_to(mass, (nenv, nbody))
    inertia = np.broadcast_to(inertia, rotation.shape)
    groups = np.broadcast_to(inputs[-1], (nenv, *inputs[-1].shape[-2:]))
    total = np.zeros(groups.shape[:2])
    center, momentum, angular, about_origin, angular_scale, origin_scale = np.zeros((6, *total.shape, 3))
    for env, group, body in np.argwhere(groups):
        index = env, group
        item = env, body
        total[index] += mass[item]
        center[index] += mass[item] * position[item]
        momentum[index] += mass[item] * velocity[item]
    divisor = np.where(total > 0, total, 1)[..., None]
    center /= divisor
    for env, group, body in np.argwhere(groups):
        index = env, group
        item = env, body
        world = rotation[item] @ inertia[item] @ rotation[item].T
        spin = world @ omega[item]
        linear = mass[item] * velocity[item]
        orbit = np.cross(position[item] - center[index], linear)
        shifted = np.cross(position[item] - origin[env], linear)
        angular[index] += spin + orbit
        about_origin[index] += spin + shifted
        angular_scale[index] += abs(spin) + abs(orbit)
        origin_scale[index] += abs(spin) + abs(shifted)
    fields = dict(mass=total, com=center, linmom=momentum, linvel=momentum / divisor, angmom=angular)
    return fields, angular_scale, about_origin, origin_scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('shared', [False, True])
def test_per_body_and_origin(dtype, nenv, shared):
    inputs = sample(dtype, nenv, shared)
    for array in inputs:
        array.flags.writeable = False
    origin = np.random.default_rng(35).normal(size=(nenv, 3)).astype(dtype)
    expected, scale, shifted, shifted_scale = reference(inputs, origin)
    with np.errstate(all='raise'):
        result = body_group_momentum(*inputs)
    valid = expected['mass'] > 0
    np.testing.assert_array_equal(result['valid'], valid, strict=True)
    for name, target in expected.items():
        assert result[name].dtype == dtype
        np.testing.assert_array_equal(result[name][~valid], 0)
        reference_check(result[name], target, scale if name == 'angmom' else None)
    transfer = np.cross(result['com'].astype(float) - origin[:, None], result['linmom'].astype(float))
    reference_check((result['angmom'] + transfer).astype(dtype), shifted, shifted_scale)


def pair(dtype):
    mass = np.array([1, 3], dtype=dtype)
    inertia = np.array([np.diag([2, 3, 4]), np.diag([3, 4, 5])], dtype=dtype)
    position = np.array([[[-3, 0, 0], [1, 0, 0]]], dtype=dtype)
    rotation = np.tile(np.eye(3, dtype=dtype), (1, 2, 1, 1))
    return mass, inertia, position, rotation, np.zeros_like(position), np.zeros_like(position), np.ones((1, 2), bool)


def test_rotated_spin(dtype):
    mass, inertia, position, rotation, velocity, omega, groups = pair(dtype)
    groups[0, 1] = False
    rotation[0, 0] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    omega[0, 0] = [1, 2, 3]
    velocity[0, 0] = [4, 5, 6]
    result = body_group_momentum(mass, inertia, position, rotation, velocity, omega, groups)
    np.testing.assert_array_equal(result['angmom'], [[[4, 4, 9]]])
    np.testing.assert_array_equal(result['linvel'], [[[4, 5, 6]]])


def test_orbital_only(dtype):
    inputs = pair(dtype)
    inputs[4][0, :, 1] = [-6, 2]
    result = body_group_momentum(*inputs)
    np.testing.assert_array_equal(result['linmom'], 0)
    np.testing.assert_array_equal(result['angmom'], [[[0, 0, 24]]])


@pytest.mark.parametrize('omega', [[0, 0, 0], [1, 0, 0], [0, -2, 3]])
@pytest.mark.parametrize('moving', [False, True])
def test_rigid_motion(dtype, omega, moving):
    mass, inertia, position, rotation, velocity, angular, groups = pair(dtype)
    center = np.array([8, -12, 5] if moving else [0, 0, 0], dtype=dtype)
    boost = np.array([3, 4, -7] if moving else [0, 0, 0], dtype=dtype)
    angular[:] = omega
    velocity[:] = boost + np.cross(angular, position)
    result = body_group_momentum(mass, inertia, position + center, rotation, velocity, angular, groups)
    np.testing.assert_array_equal(result['mass'], [[4]])
    np.testing.assert_array_equal(result['com'][0, 0], center)
    np.testing.assert_array_equal(result['linmom'][0, 0], 4 * boost)
    np.testing.assert_array_equal(result['linvel'][0, 0], boost)
    np.testing.assert_array_equal(result['angmom'][0, 0], np.array([5, 19, 21]) * omega)


def test_overlap_and_empty(dtype):
    inputs = pair(dtype)
    groups = np.zeros((1, 4, 2), bool)
    groups[0, 0, [0, 0, 1]] = True
    groups[0, 1, 1] = True
    groups[0, 2] = groups[0, 0]
    result = body_group_momentum(*inputs[:-1], groups)
    np.testing.assert_array_equal(result['mass'], [[4, 3, 4, 0]])
    np.testing.assert_array_equal(result['valid'], [[True, True, True, False]])
    np.testing.assert_array_equal(result['com'][0, :, 0], [0, 1, 0, 0])


@pytest.mark.parametrize('groups', [np.ones((2, 2), int), np.ones((2, 1, 2), bool), np.ones((1, 3), bool)])
def test_bad_membership(groups):
    with pytest.raises(ValueError, match='membership'):
        body_group_momentum(*pair(np.float64)[:-1], groups)


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path_factory, compiler):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group

    def run(kernel, inputs):
        data = group.bind(*inputs)
        batches = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path_factory.mktemp('momentum')
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert outputs[-1].dtype == np.int32
            assert np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        result = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            field = getattr(data, name)
            values = np.concatenate(parts).reshape(-1, *field.shape[1:])[:data.nenv]
            result[name] = values.astype(bool) if name == 'valid' else values
        kernel_check(inputs, result)
        return result

    return run


def kernel_check(inputs, actual):
    expected = kernel_reference(*inputs)
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual['valid'], expected['valid'], strict=True)
    mass, inertia, position, rotation, velocity, omega, members = inputs
    weights = np.where(members, mass[..., None, :], 0.)
    spin = _matvec(rotation, _matvec(inertia, _matvec(rotation.swapaxes(-1, -2), omega)))
    relative = velocity[:, None] - expected['linvel'][:, :, None]
    orbit = np.cross(position[:, None] - expected['com'][:, :, None], weights[..., None] * relative)
    scale = (weights > 0).astype(float) @ abs(spin) + abs(orbit).sum(axis=2, dtype=float)
    for name, target in expected.items():
        if name == 'valid':
            continue
        value = actual[name]
        assert value.dtype == np.float32 and value.shape == target.shape
        np.testing.assert_array_equal(value[~expected['valid']], 0.)
        bound = 16 * np.finfo(np.float32).eps * (1 + (scale if name == 'angmom' else abs(target.astype(float))))
        ratio = abs(value.astype(float) - target) / bound
        assert ratio.max() <= 1, name


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('shared', ['none', 'all', 'mass', 'inertia'])
def test_random_frames_and_overlap(launch, nenv, shared):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = list(sample(np.float32, nenv, shared == 'all'))
    if shared in ('mass', 'inertia'):
        index = int(shared == 'inertia')
        inputs[index] = inputs[index][0]
    inputs[1][..., 0, :, :] = np.eye(3)
    for array in inputs:
        array.flags.writeable = False
    result = launch(group.build(6, 5), inputs)
    assert not result['valid'][:, :2].any()
    assert result['valid'][:, 2:4].all()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('omega', [[0, 0, 0], [1, 0, 0], [0, -2, 3]])
@pytest.mark.parametrize('moving', [False, True])
def test_rigid_translation(launch, omega, moving):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = pair(np.float32)
    center = np.array([8, -12, 5] if moving else [0, 0, 0])
    boost = np.array([3, 4, -7] if moving else [0, 0, 0])
    inputs[5][:] = omega
    inputs[4][:] = boost + np.cross(inputs[5], inputs[2])
    inputs[2][:] += center
    result = launch(group.build(2, 1), inputs)
    np.testing.assert_array_equal(result['com'][0, 0], center)
    np.testing.assert_array_equal(result['linmom'][0, 0], 4 * boost)
    np.testing.assert_array_equal(result['angmom'][0, 0], np.array([5, 19, 21]) * omega)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_change_membership(launch, nenv):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = sample(np.float32, nenv, False)
    kernel = group.build(6, 5)
    before = launch(kernel, inputs)
    inputs[-1][:] = ~inputs[-1]
    after = launch(kernel, inputs)
    for name in before:
        np.testing.assert_array_equal(before[name][:, 2], after[name][:, 0])
        np.testing.assert_array_equal(before[name][:, 0], after[name][:, 2])


@pytest.mark.simulator
@pytest.mark.compiled
def test_pure_orbit(launch):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = pair(np.float32)
    inputs[4][0, :, 1] = [-6, 2]
    result = launch(group.build(2, 1), inputs)
    np.testing.assert_array_equal(result['angmom'], [[[0, 0, 24]]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_rotated_single_spin(launch):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = pair(np.float32)
    inputs[-1][0, 1] = False
    inputs[3][0, 0] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    inputs[5][0, 0] = [1, 2, 3]
    result = launch(group.build(2, 1), inputs)
    np.testing.assert_array_equal(result['angmom'], [[[4, 4, 9]]])


@pytest.mark.simulator
def test_nki_array_entry(monkeypatch):
    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    inputs = sample(np.float32, 129, False)
    calls = []
    simulate = group.nki.simulate

    def record(function):
        calls.append(function)
        return simulate(function)

    monkeypatch.setattr(group.nki, 'simulate', record)
    kernel_check(inputs, group.body_group_momentum(*inputs))
    assert len(calls) == 2 and calls[0] is calls[1]
