"""Independent moving-frame checks for relative body snapshots.

Exercise moving-frame selection on one reusable program per backend.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.observation.relative_body_view.reference import relative_body_view
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float32, np.float64], ids=['float32', 'float64'])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()
    return float(ratio.max(initial=0))


def states(dtype, nenv, nbody, seed):
    rng = np.random.default_rng(seed)
    pos, linear, angular = rng.uniform(-1, 1, (3, nenv, nbody, 3))
    quat = rng.normal(size=(nenv, nbody, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return tuple(field.astype(dtype) for field in (pos, quat, linear, angular))


def transform(pos, quat, linear, angular):
    pose = np.eye(4)
    derivative = np.zeros((4, 4))
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
    pose[:3, :3] = rotation.reshape(3, 3)
    pose[:3, 3] = pos
    wx, wy, wz = angular
    skew = np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])
    derivative[:3, :3] = skew @ pose[:3, :3]
    derivative[:3, 3] = linear
    return pose, derivative


def reference(state, refs, targets):
    pos = np.zeros((*targets.shape, 3))
    quat = np.zeros((*targets.shape, 4))
    quat[..., 0] = 1
    linear, angular = np.zeros_like(pos), np.zeros_like(pos)
    for row, ref in enumerate(refs):
        bodies = list(zip(*(field[row].astype(np.float64) for field in state), strict=True))
        frames = [transform(*body) for body in bodies]
        base, rate = (np.eye(4), np.zeros((4, 4))) if ref == -1 else frames[ref]
        for slot, target in enumerate(targets[row]):
            if target == -1:
                continue
            pose, derivative = frames[target]
            local = np.linalg.solve(base, pose)
            speed = np.linalg.solve(base, derivative - rate @ local)
            spin = speed[:3, :3] @ local[:3, :3].T
            pos[row, slot] = local[:3, 3]
            linear[row, slot] = speed[:3, 3]
            angular[row, slot] = spin[2, 1], spin[0, 2], spin[1, 0]
            mujoco.mju_mat2Quat(quat[row, slot], local[:3, :3].flatten())
            sign_ref = bodies[target][1].copy()
            if ref != -1:
                mujoco.mju_mulQuat(sign_ref, bodies[ref][1] * [1, -1, -1, -1], bodies[target][1])
            if sign_ref @ quat[row, slot] < 0:
                quat[row, slot] *= -1
    return pos, quat, linear, angular


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('seed', [174, 905])
def test_homogeneous(dtype, nenv, seed, record_property):
    state = states(dtype, nenv, 6, seed)
    rng = np.random.default_rng(seed + 1)
    refs = rng.integers(-1, 6, nenv)
    targets = rng.integers(-1, 6, (nenv, 7))
    refs[-1] = 3
    targets[-1] = [5, 0, 3, -1, 2, 5, 1]
    if nenv > 1:
        refs[:2] = [-1, 0]
        targets[-2] = [1, 3, 4, 5, 2, 0, 1]
    result = relative_body_view(*state, refs, targets)
    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, targets != -1)
    for name, actual, expected in zip(result._fields[:-1], result[:-1], reference(state, refs, targets), strict=True):
        assert actual.dtype == dtype
        record_property(name, check(actual, expected))


@pytest.mark.parametrize('omega', [-2, 0, 3])
def test_position_difference(dtype, omega):
    pos = np.array([[[1, 2, 3], [5, 0, 1]]], dtype=dtype)
    quat = np.array([[[0, 0, 0, 1], [1, 0, 0, 0]]], dtype=dtype)
    linear = np.array([[[1, 2, 3], [1, 2, -1]]], dtype=dtype)
    angular = np.array([[[0, 0, omega], [2, -3, 1]]], dtype=dtype)
    result = relative_body_view(pos, quat, linear, angular, [0], [[1]])

    def local_at(time):
        sine = omega * time
        cosine = np.sqrt(1 - sine**2)
        axes = np.array([[-cosine, sine, 0], [-sine, -cosine, 0], [0, 0, 1]])
        origins = pos[0].astype(np.float64) + time * linear[0].astype(np.float64)
        return axes.T @ (origins[1] - origins[0])

    step = 1 / 16
    velocity = (local_at(step) - local_at(-step)) / (2 * step)
    check(result.linvel[0, 0], velocity)
    np.testing.assert_array_equal(result.pos[0, 0], [-4, 2, -2])
    np.testing.assert_array_equal(result.quat[0, 0], [0, 0, 0, -1])
    np.testing.assert_array_equal(result.angvel[0, 0], [-2, 3, 1 - omega])


def test_rigid_pair(dtype):
    pos = np.array([[[2, 1, 0], [2, 1, 4]]], dtype=dtype)
    quat = np.full((1, 2, 4), 0.5, dtype=dtype)
    linear = np.array([[[1, 2, 3], [9, -2, 3]]], dtype=dtype)
    angular = np.broadcast_to(np.array([1, 2, 3], dtype=dtype), pos.shape)
    result = relative_body_view(pos, quat, linear, angular, [0], [[1]])
    np.testing.assert_array_equal(result.pos[0, 0], [0, 4, 0])
    np.testing.assert_array_equal(result.linvel, 0)
    np.testing.assert_array_equal(result.angvel, 0)


def test_only_tail_active(dtype):
    state = states(dtype, 129, 3, 246)
    refs = np.zeros(129, dtype=np.int32)
    targets = np.full((129, 2), -1, dtype=np.int32)
    refs[-1] = -1
    targets[-1] = [2, 0]
    result = relative_body_view(*state, refs, targets)
    np.testing.assert_array_equal(result.valid, targets >= 0)
    for actual, source in zip(result[:-1], state, strict=True):
        np.testing.assert_array_equal(actual[-1], source[-1, [2, 0]])
        if actual is result.quat:
            np.testing.assert_array_equal(actual[:-1, :, 0], 1)
            np.testing.assert_array_equal(actual[:-1, :, 1:], 0)
        else:
            np.testing.assert_array_equal(actual[:-1], 0)


def test_world_self_padding_and_snapshot(dtype):
    state = states(dtype, 2, 3, 715)
    for field in state:
        field[:, -1] = np.nan
        field.flags.writeable = False
    targets = np.array([[1, -1, 0, 1], [0, 0, -1, -1]])
    result = relative_body_view(*state, [-1, 0], targets)
    np.testing.assert_array_equal(result.valid, targets >= 0)
    for actual, source in zip(result[:-1], state, strict=True):
        np.testing.assert_array_equal(actual[0, [0, 2, 3]], source[0, [1, 0, 1]])
        neutral = np.zeros_like(actual)
        if actual is result.quat:
            neutral[..., 0] = 1
        np.testing.assert_array_equal(actual[1], neutral[1])
        np.testing.assert_array_equal(actual[0, 1], neutral[0, 1])
        actual[0, 0] = 0
        np.testing.assert_array_equal(actual[0, 3], source[0, 1])


@pytest.mark.parametrize(('nbody', 'width'), [(0, 3), (4, 0)])
def test_empty_selection(dtype, nbody, width):
    result = relative_body_view(*states(dtype, 7, nbody, 12), [-1] * 7, np.full((7, width), -1))
    assert result.valid.shape == (7, width)
    assert not result.valid.any()
    for field in (result.pos, result.linvel, result.angvel, result.quat[..., 1:]):
        assert field.shape == (7, width, 3)
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.quat[..., 0], 1)


@pytest.mark.parametrize(('refs', 'targets', 'error'), [
    ([2], [[0]], IndexError), ([-2], [[0]], IndexError),
    ([0], [[2]], IndexError), ([0], [[-2]], IndexError),
    ([False], [[0]], ValueError), ([0], [[1.0]], ValueError),
    ([[1]], [[0]], ValueError), ([0], [1], ValueError), ([0], [[1], [0]], ValueError),
])
def test_bad_selection(refs, targets, error):
    with pytest.raises(error):
        relative_body_view(*states(np.float64, 1, 2, 46), refs, targets)


@pytest.mark.parametrize('field', range(4))
def test_bad_state(field):
    state = list(states(np.float32, 1, 2, 21))
    state[field] = state[field].astype(np.float64)
    with pytest.raises(ValueError, match='dtype'):
        relative_body_view(*state, [0], [[1]])
    state[field] = state[field][..., :-1].astype(np.float32)
    with pytest.raises(ValueError, match='shape'):
        relative_body_view(*state, [0], [[1]])


check_transform = check
transform_reference = reference


def case(nenv, seed):
    rng = np.random.default_rng(seed)
    refs = rng.integers(-1, 6, nenv)
    targets = rng.integers(-1, 6, (nenv, 7))
    refs[-1] = 3
    targets[-1] = [5, 0, 3, -1, 2, 5, 1]
    return (*states(np.float32, nenv, 6, seed + 1), refs, targets)


def kernel_check(args, batches):
    from neuron_sim.sensors.observation.relative_body_view import kernel as device
    expected = relative_body_view(*args)
    refs, targets = args[-2:]
    exact = (refs[:, None] == -1) | (targets == refs[:, None]) | (targets == -1)
    results = []
    fields = zip(*batches, strict=True)
    for name, parts, reference in zip(expected._fields, fields, expected, strict=True):
        actual = np.concatenate(parts).reshape(-1, *reference.shape[1:])[:len(refs)]
        if name == 'valid':
            np.testing.assert_array_equal(actual, reference.astype(np.int32), strict=True)
        else:
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual[exact].view(np.uint32), reference[exact].view(np.uint32))
            target = reference.astype(np.float64)
            error = abs(actual - target)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
            assert ratio.max() <= 1, name
        results.append(actual)
    return device.RelativeBodyView(*results)


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def evaluate(request, tmp_path_factory):
    from neuron_sim.sensors.observation.relative_body_view import kernel as device
    args = case(7, 451)
    spec, data = device.bind(*args)
    kernel = device.build(spec)
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        initial, launch = compile_replay(kernel, data, tmp_path_factory.mktemp('relative'))
        kernel_check(args, [initial])

    def execute(inputs):
        current, frame = device.bind(*inputs)
        assert current == spec
        batches = [launch(*batch) for batch in kernel.batches(frame)]
        assert len(batches) == (frame.nenv + 127) // 128
        return kernel_check(inputs, batches)

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('seed', [174, 905, 1234])
def test_mixed(evaluate, nenv, seed):
    evaluate(case(nenv, seed))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rebind(evaluate, nenv):
    args = case(nenv, 211)
    refs, targets = args[-2:]
    original = evaluate(args)
    refs[:] = (refs + 1) % 6
    changed = evaluate(args)
    assert not np.array_equal(original.pos, changed.pos)
    targets[:] = [1, 5, 2, 4, 3, 0, 1]
    assert evaluate(args).valid.all()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [7, 129])
def test_permutation(evaluate, nenv):
    args = case(nenv, 791)
    original = evaluate(args)
    order = np.random.default_rng(127).permutation(nenv)
    permuted = evaluate(tuple(array[order] for array in args))
    for actual, source in zip(permuted, original, strict=True):
        np.testing.assert_array_equal(actual, source[order])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('selection', ['self', 'world', 'empty', 'tail'])
def test_selection(evaluate, selection):
    args = case(129, 46)
    refs, targets = args[-2:]
    if selection == 'self':
        refs[:] = np.arange(len(refs)) % 6
        targets[:] = refs[:, None]
    elif selection == 'world':
        refs.fill(-1)
        targets[:] = [0, 5, 1, -1, 3, 2, 4]
    else:
        targets.fill(-1)
        if selection == 'tail':
            targets[-1] = [1, 2, 5, 0, 3, 4, -1]
    evaluate(args)


@pytest.mark.simulator
@pytest.mark.compiled
def test_moving_frame(evaluate):
    args = case(1, 111)
    pos, quat, linear, angular, refs, targets = args
    refs[:] = 0
    targets[:] = [1, 0, -1, 1, 2, 3, 4]
    pos[0, :2] = [[2, 1, 0], [2, 1, 4]]
    quat[0, :2] = .5
    linear[0, :2] = [[1, 2, 3], [9, -2, 3]]
    angular[0, :2] = [1, 2, 3]
    result = evaluate(args)
    np.testing.assert_array_equal(result.pos[0, 0], [0, 4, 0])
    np.testing.assert_array_equal(result.linvel[0, 0], 0)
    np.testing.assert_array_equal(result.angvel[0, 0], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_homogeneous_transform(evaluate):
    args = case(7, 174)
    result = evaluate(args)
    for actual, expected in zip(result[:-1], transform_reference(args[:4], *args[-2:]), strict=True):
        check_transform(actual, expected)


@pytest.mark.simulator
@pytest.mark.compiled
def test_unselected_nan(evaluate):
    args = case(7, 992)
    for state in args[:4]:
        state[:, 0] = np.nan
    args[-2][:] = [-1, 2, 5, 3, -1, 1, 4]
    args[-1][:] = [3, 4, -1, 2, 5, 1, -1]
    evaluate(args)


@pytest.mark.simulator
@pytest.mark.parametrize(('nbody', 'nslot'), [(0, 3), (1, 1), (4, 0), (9, 5)])
def test_nki_public_view(nbody, nslot):
    from neuron_sim.sensors.observation.relative_body_view import kernel as device
    args = (*states(np.float32, 7, nbody, 55), np.full(7, -1), np.full((7, nslot), nbody - 1))
    for actual, expected in zip(device.relative_body_view(*args), relative_body_view(*args), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize(('refs', 'targets', 'error'), [
    ([-2], [[0]], IndexError), ([0], [[2**32]], IndexError), ([True], [[0]], ValueError),
    ([0], [[1.5]], ValueError), ([0], [1], ValueError),
])
def test_nki_invalid_ids(refs, targets, error):
    from neuron_sim.sensors.observation.relative_body_view import kernel as device
    with pytest.raises(error):
        device.bind(*states(np.float32, 1, 3, 57), refs, targets)
