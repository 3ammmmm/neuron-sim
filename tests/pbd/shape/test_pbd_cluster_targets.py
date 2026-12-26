"""Analytic rigid fits, planar least squares and independent nodal replay, then physical NKI and compiler-simulated
batches against the float32 reference.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_cluster_targets.reference import ClusterTargets, pbd_cluster_targets


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    reference = np.broadcast_to(np.asarray(expected, float), actual.shape)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = abs(actual.astype(float) - reference) / bound
    assert ratio.max(initial=0) <= 1


def _reference_case(dtype, environments=1, clusters=1, rows=4):
    particles = (environments, 4)
    shape = (environments, clusters, rows)
    position = np.broadcast_to(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype),
                               (*particles, 3)).copy()
    barycentric = np.broadcast_to(np.eye(rows, 4, dtype=dtype), (*shape, 4)).copy()
    return dict(timestep=1, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                mass=np.ones(particles, dtype), membership=np.ones((*shape[:2], 4), bool), barycentric=barycentric,
                target=barycentric @ position[:, None], weights=np.ones(shape, dtype),
                compliance=np.zeros(shape, dtype),
                fixed=np.zeros(particles, bool), valid=np.ones(particles, bool), target_valid=np.ones(shape, bool),
                iterations=1)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_uniform_rigid_transform(dtype, environments):
    data = _reference_case(dtype, environments)
    rng = np.random.default_rng(560)
    quaternion = rng.normal(size=(environments, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    matrices = np.empty((environments, 3, 3))
    for quat, matrix in zip(quaternion, matrices, strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), quat)
    shift = rng.uniform(-0.5, 0.5, (environments, 1, 3))
    expected = data['position'] @ matrices.transpose(0, 2, 1) + shift
    data['target'][:, 0] = expected
    result = pbd_cluster_targets(**data)
    for field in result[:-3]:
        assert field.dtype == dtype
    _reference_check(result.rotation[:, 0], matrices)
    _reference_check(result.translation, shift)
    _reference_check(result.fitted_target[:, 0], expected)
    _reference_check(result.position, expected)
    _reference_check(result.velocity, expected - data['position'])
    _reference_check(result.reaction_force[:, 0], data['position'] - expected)
    np.testing.assert_array_equal(result.free_rotation, 0)


@pytest.mark.parametrize('confidence', [1, 7])
def test_weighted_planar_least_squares(dtype, confidence):
    data = _reference_case(dtype)
    source = np.array([[0, 0], [2, 0], [0, 1], [2, 1]], float)
    destination = np.array([[1, 2], [1, 4], [0, 2], [1, 3]], float)
    weights = np.array([1, 2, 3, confidence], float)
    data['position'][0, :, :2] = source
    data['position'][0, :, 2] = 0
    data['target'][0, 0, :, :2] = destination
    data['target'][0, 0, :, 2] = 1
    data['weights'][0, 0] = weights
    pairs = [(first, second) for first in range(4) for second in range(first)]

    def correlation(sign):
        return sum(weights[first] * weights[second] * complex(*(destination[first] - destination[second]))
                   * complex(*((source[first] - source[second]) * [1, -sign])) for first, second in pairs)

    moment, normal = max(((correlation(sign), sign) for sign in (1, -1)), key=lambda pair: abs(pair[0]))
    phase = moment / abs(moment)
    rotation = np.array([[phase.real, -normal * phase.imag, 0], [phase.imag, normal * phase.real, 0], [0, 0, normal]])
    rotated = data['position'][0] @ rotation.T
    shift = np.average(data['target'][0, 0] - rotated, axis=0, weights=weights)
    result = pbd_cluster_targets(**data)
    _reference_check(result.rotation, rotation)
    _reference_check(result.translation, shift)
    _reference_check(result.position, rotated + shift)
    np.testing.assert_array_equal(result.free_rotation, 0)


def test_conflicting_weights(dtype):
    data = _reference_case(dtype, 2, rows=2)
    data['barycentric'][:, :, 1] = [1, 0, 0, 0]
    data['target'][:, 0] = [[0, 1, 1], [4, 1, 1]]
    data['weights'][:, 0] = [[1, 3], [3, 1]]
    result = pbd_cluster_targets(**data)
    _reference_check(result.translation[:, 0], [[2, 0, 0], [0, 0, 0]])
    _reference_check(result.position[:, 0], [[3, 1, 1], [1, 1, 1]])
    _reference_check(result.reaction_force.sum(axis=(1, 2)), [[-2, 0, 0], [0, 0, 0]])
    _reference_check(result.free_rotation, np.eye(3))


@pytest.mark.parametrize('direction', [[0, 1, 0], [-1, 0, 0], [0, 0.6, 0.8]])
def test_free_twist(dtype, direction):
    data = _reference_case(dtype, 7, rows=3)
    distances = np.array([-1, 0, 2])
    data['position'][:, :3] = distances[:, None] * np.array([1, 0, 0])
    angle = np.arange(7)
    data['position'][:, 3, 1] = np.cos(angle)
    data['position'][:, 3, 2] = np.sin(angle)
    data['velocity'][:, 3, 1] = 0.5
    data['target'][:] = distances[:, None] * direction
    result = pbd_cluster_targets(**data)
    _reference_check(result.free_rotation, np.outer(direction, direction))
    _reference_check(result.rotation[..., 0], direction)
    _reference_check(np.linalg.det(result.rotation), 1)
    _reference_check(result.position[:, :3], distances[:, None] * direction)
    np.testing.assert_array_equal(result.position[:, 3], (data['position'] + data['velocity'])[:, 3])
    torque = np.cross(result.fitted_target, result.reaction_force).sum(axis=2)
    _reference_check((torque * np.asarray(direction, dtype)).sum(axis=-1), 0)


def test_reflection_proper_rotation(dtype):
    data = _reference_case(dtype)
    data['position'] *= [3, 2, 1]
    data['target'][:, 0] = data['position'] * [-1, 1, 1]
    result = pbd_cluster_targets(**data)
    _reference_check(result.rotation, np.diag([-1, 1, -1]))


def test_rotated_material_points_with_fixed_support(dtype):
    data = _reference_case(dtype, rows=3)
    data['fixed'][0, 0] = True
    data['barycentric'][0, 0] = [[0.5, 0.5, 0, 0], [0.5, 0, 0.5, 0], [0.5, 0, 0, 0.5]]
    data['mass'][0] = [2, 1, 2, 4]
    data['weights'][0, 0] = [1, 3, 2]
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    shift = np.array([0.25, 0, 0.5])
    data['target'][0, 0] = rotation.T + shift
    result = pbd_cluster_targets(**data)
    _reference_check(result.rotation, rotation)
    _reference_check(result.translation, shift)
    displacement = 2 * (rotation.T + shift - np.eye(3))
    _reference_check(result.position[:, 1:], data['position'][:, 1:] + displacement)
    _reference_check(result.reaction_force, -2 * np.array([1, 2, 4])[:, None] * displacement)
    np.testing.assert_array_equal(result.position[:, 0], data['position'][:, 0])
    np.testing.assert_array_equal(result.velocity[:, 0], 0)


@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_shared_material_points(dtype, rounds):
    data = _reference_case(dtype, clusters=2, rows=1)
    data['iterations'] = rounds
    data['timestep'] = 0.5
    data['velocity'][0, 1] = [1, 0, 0]
    data['acceleration'][0, 2] = [0, 2, 0]
    data['fixed'][0, 0] = True
    data['position'][0, 0, 1] = -0.0
    data['mass'][0] = [1, 2, 4, 1]
    data['weights'][0, :, 0] = [2, 0.5]
    data['compliance'][0, :, 0] = [0.25, 0.125]
    data['barycentric'][0, :, 0] = [[0.25, 0.75, 0, 0], [0, 0.5, 0.5, 0]]
    data['target'][0, :, 0] = [[2, 1, 0], [-1, 0, 2]]
    predicted = data['position'][0].astype(float)
    predicted[1, 0] += 0.5
    predicted[2, 1] += 0.5
    state = predicted.ravel().copy()
    metric = np.diag(np.repeat([0, 0.5, 0.25, 1], 3))
    jacobian = np.kron(data['barycentric'][0, :, 0], np.eye(3))
    multiplier = np.zeros((2, 3))
    for _ in range(rounds):
        for row, softness in enumerate([0.5, 1]):
            block = jacobian[3 * row:3 * row + 3]
            rhs = data['target'][0, row, 0] - block @ state - softness * multiplier[row]
            change = np.linalg.solve(block @ metric @ block.T + softness * np.eye(3), rhs)
            state += metric @ block.T @ change
            multiplier[row] += change
    result = pbd_cluster_targets(**data)
    _reference_check(result.predicted_position, predicted)
    _reference_check(result.rotation, np.eye(3))
    _reference_check(result.free_rotation, np.eye(3))
    _reference_check(result.translation[0], data['target'][0, :, 0] - (jacobian @ predicted.ravel()).reshape(2, 3))
    _reference_check(result.position, state.reshape(4, 3))
    _reference_check(result.velocity, 2 * (state.reshape(4, 3) - data['position']))
    _reference_check(result.multiplier[0, :, 0], multiplier)
    _reference_check(result.reaction_force[0, :, 0], -4 * multiplier)
    assert result.position[0, 0].tobytes() == data['position'][0, 0].tobytes()
    np.testing.assert_array_equal(result.velocity[0, 0], 0)


@pytest.mark.parametrize('rows', [0, 4])
def test_released(dtype, rows):
    data = _reference_case(dtype, rows=rows)
    data['weights'].fill(0)
    data['target'].fill(np.nan)
    data['velocity'].fill(0.5)
    result = pbd_cluster_targets(**data)
    np.testing.assert_array_equal(result.position, data['position'] + 0.5)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.translation, 0)
    np.testing.assert_array_equal(result.no_response, True)
    np.testing.assert_array_equal(result.bad_target, False)
    np.testing.assert_array_equal(result.reaction_force, 0)
    _reference_check(result.free_rotation, np.eye(3))
    _reference_check(result.rotation, np.eye(3))


def test_mixed_batch_and_reset(dtype):
    data = _reference_case(dtype, 129)
    data['target'] += [1, 0, 0]
    clean = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in data.items()}
    data['target'][::8, 0, 0] = np.nan
    data['weights'][1::8, 0, 0] = np.inf
    data['compliance'][2::8, 0, 0] = -1
    data['barycentric'][3::8, 0, 0] = np.inf
    data['target_valid'][4::8, 0, 0] = False
    data['target'][4::8, 0, 0] = np.inf
    data['membership'][5::8, 0, 0] = False
    data['valid'][6::8, 0] = False
    data['position'][6::8, 0] = np.nan
    data['fixed'][7::8] = True
    data['target'][7::8, 0] = data['position'][7::8] * [-1, -1, 1]
    with np.errstate(all='raise'):
        result = pbd_cluster_targets(**data)
    bad = np.zeros((129, 1, 4), bool)
    bad[:, 0, 0] = np.arange(129) % 8 < 4
    active = np.ones_like(bad)
    active[:, 0, 0] = np.arange(129) % 8 == 7
    movable = active & ~data['fixed'][:, None]
    np.testing.assert_array_equal(result.bad_target, bad)
    np.testing.assert_array_equal(result.active, active)
    np.testing.assert_array_equal(result.no_response, ~movable)
    np.testing.assert_array_equal(result.multiplier[~movable], 0)
    np.testing.assert_array_equal(result.reaction_force[~movable], 0)
    np.testing.assert_array_equal(result.fitted_target[~active], 0)
    expected = clean['position'].copy()
    expected[6::8, 0] = 0
    expected[..., 0] += movable[:, 0]
    _reference_check(result.position, expected)
    _reference_check(result.rotation[7::8], np.diag([-1, -1, 1]))
    np.testing.assert_array_equal(result.position[7::8], data['position'][7::8])
    np.testing.assert_array_equal(result.velocity[7::8], 0)
    selected = np.arange(129) % 3 == 0
    for key, value in clean.items():
        if isinstance(value, np.ndarray):
            data[key][selected] = value[selected]
    reset = pbd_cluster_targets(**data)
    _reference_check(reset.position[selected], clean['position'][selected] + [1, 0, 0])
    _reference_check(reset.reaction_force[selected], [-1, 0, 0])
    np.testing.assert_array_equal(reset.bad_target[selected], False)
    np.testing.assert_array_equal(reset.active[selected], True)
    for before, after in zip(result, reset, strict=True):
        np.testing.assert_array_equal(before[~selected], after[~selected])


CASES = ('point', 'line', 'opposite', 'conflict', 'fixed', 'shared', 'rigid', 'reflection', 'tail', 'withdraw')


def _kernel_case(case):
    nenv = {'point': 1, 'tail': 129}.get(case, 7)
    rng = np.random.default_rng(156)
    shape = (nenv, 2, 4)
    position = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, .75, 0], [0, 0, .5]], np.float32), (nenv, 1, 1))
    position[:, 0, 2] = np.arange(nenv) / 512
    weights = np.ones(shape, np.float32)
    weights[:, 1] = 0
    barycentric = np.tile(np.eye(4, dtype=np.float32), (nenv, 2, 1, 1))
    target = np.repeat(position[:, None], 2, axis=1)
    target[:, 0] += [.25, -.25, .125]
    target[:, 1] += [-.125, .25, .375]
    data = dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                mass=rng.uniform(.75, 2, position.shape[:2]).astype(np.float32), membership=np.ones(shape, bool),
                barycentric=barycentric, target=target, weights=weights, compliance=np.full(shape, .375, np.float32),
                fixed=np.zeros(position.shape[:2], bool), valid=np.ones(position.shape[:2], bool),
                target_valid=np.ones(shape, bool), iterations=2)
    if case == 'point':
        weights[:, 0, 1:] = 0
        barycentric[:, 0, 0] = [.5, 0, 0, .5]
        data['compliance'].fill(0)
    elif case in ('line', 'opposite'):
        position[:, 0] = 0
        weights[:, 0, 2:] = 0
        target[:, 0, 1] = target[:, 0, 0] + ([-1, 0, 0] if case == 'opposite' else [0, .75, 1])
    elif case == 'conflict':
        barycentric[:, 0, 1:] = [1, 0, 0, 0]
        weights[:, 0, 2] = np.arange(nenv) + 1
    elif case == 'fixed':
        data['fixed'][:, :2] = True
        data['fixed'][-1] = True
        data['velocity'][:] = .125
        data['acceleration'][:] = [-.25, .25, 0]
    elif case in ('shared', 'withdraw'):
        weights[:, 1] = [2, 1, 0, 1]
        barycentric[:, 1, 0] = [.25, .75, 0, 0]
        barycentric[:, 0, 1] = [0, .5, .5, 0]
        data['velocity'][:, 2, 1] = .125
        data['acceleration'][:, 1, 2] = .25
    elif case == 'rigid':
        matrices, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
        target[:, 0] = position @ matrices + rng.uniform(-.5, .5, (nenv, 1, 3))
        weights[:, 0] = rng.uniform(.5, 2, (nenv, 4))
    elif case == 'reflection':
        target[:, 0, :, 2] *= -1
    elif case == 'tail':
        target[::9, 0, 0] = np.nan
        weights[1::9, 0, 1] = np.inf
        data['compliance'][2::9, 0, 2] = -1
        barycentric[3::9, 0, 1] = np.nan
        data['membership'][4::9, 0, 1] = False
        data['valid'][5::9, 2] = False
        position[5::9, 2] = np.nan
        data['target_valid'][6::9, 0, 0] = False
        weights[7::9, 0, 1] = np.nan
        barycentric[8::9, 0, 0] *= .5
        weights[-1, 1, 0] = 3
    return data


def _kernel_check(actual, expected, data):
    for name, value, reference in zip(ClusterTargets._fields, actual, expected, strict=True):
        assert value.shape == reference.shape
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(value, reference.astype(np.int32), strict=True, err_msg=name)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all()
        if name in ('predicted_position', 'position', 'velocity'):
            mask = data['fixed'] | ~data['valid']
            np.testing.assert_array_equal(value[mask].view(np.uint32), reference[mask].view(np.uint32))
        if name in ('multiplier', 'reaction_force', 'fitted_target'):
            mask = ~expected.active if name == 'fitted_target' else expected.no_response
            np.testing.assert_array_equal(value[mask].view(np.uint32), reference[mask].view(np.uint32))
        bound = 16 * np.finfo(np.float32).eps * (1. + abs(reference.astype(np.float64)))
        error = np.abs(value.astype(np.float64) - reference) / bound
        assert error.max() <= 1, (name, error.max(), np.unravel_index(error.argmax(), error.shape))


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.pbd.shape.pbd_cluster_targets import kernel as device

    result = device.build((4, 2, 4, 2))
    assert result.writes == ClusterTargets._fields
    assert 0 < result.sbuf_peak <= device.conv.CAPACITY
    return result


@pytest.fixture(params=(pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)))
def launch(request, monkeypatch, tmp_path, kernel):
    if request.param == 'nki':
        return kernel.simulate_batch
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    def compiled(*args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, tiles = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
        assert 'TENSOR_TENSOR' in stats
        return tiles

    return compiled


def _run(kernel, launch, data):
    expected = pbd_cluster_targets(**data)
    frame = SimpleNamespace(**data)
    frame.nenv = len(frame.position)
    frame.timestep = np.full(frame.nenv, frame.timestep, np.float32)
    batches = [launch(*args) for args in kernel.batches(frame)]
    assert len(batches) == (frame.nenv + 127) // 128
    outputs = ClusterTargets(*(np.concatenate(parts)[:frame.nenv].reshape(reference.shape)
                               for parts, reference in zip(zip(*batches, strict=True), expected, strict=True)))
    _kernel_check(outputs, expected, data)
    return outputs


@pytest.mark.parametrize('case', CASES)
def test_cluster_targets(kernel, launch, case):
    data = _kernel_case(case)
    result = _run(kernel, launch, data)
    if case == 'withdraw':
        assert np.any(result.reaction_force[:, 1])
        data['position'] = result.position
        data['velocity'] = result.velocity
        data['weights'][:, 1] = 0
        data['target_valid'][:, 0, 2:] = False
        data['membership'][:, 0, 1] = False
        data['target'][:, 0, 0] += [.25, 0, .125]
        updated = _run(kernel, launch, data)
        assert not updated.active[:, 1].any() and not updated.reaction_force[:, 1].any()
        assert np.any(updated.reaction_force[:, 0])
    elif case == 'tail':
        assert result.bad_target.any() and result.active[-1, 1, 0] and not result.active[0, 1, 0]
    elif case == 'shared':
        wrong = dict(data, target=data['target'][:, ::-1].copy())
        with pytest.raises(AssertionError):
            _kernel_check(result, pbd_cluster_targets(**wrong), data)


@pytest.mark.simulator
@pytest.mark.parametrize('rows', (0, 3))
def test_nki_zero_sweeps(rows):
    from neuron_sim.pbd.shape.pbd_cluster_targets import kernel as device

    data = _kernel_case('shared')
    data['iterations'] = 0
    for name in ('weights', 'target_valid', 'compliance', 'barycentric', 'target'):
        data[name] = data[name][:, :1, :rows]
    data['membership'] = data['membership'][:, :1]
    result = device.pbd_cluster_targets(**data)
    expected = pbd_cluster_targets(**data)
    for value, reference in zip(result, expected, strict=True):
        assert value.dtype == reference.dtype and value.shape == reference.shape
        if value.dtype == np.bool_:
            np.testing.assert_array_equal(value, reference)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(np.float64)))
            assert np.all(abs(value.astype(np.float64) - reference) <= bound)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    assert not result.multiplier.any() and not result.reaction_force.any()
