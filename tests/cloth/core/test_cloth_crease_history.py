"""Independent projected rays, virtual work and cyclic loading for plastic folds, then the kernel against the reference.

Kernel part: replay changing cloth frames on one static hinge program at both levels.
"""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_crease_history.reference import cloth_crease_history
from neuron_sim.cloth.core.cloth_crease_history.reference import cloth_crease_history as numpy_ref
from tests.rigid.tendons.test_current_path import _compile

HINGE = np.array([[0, 1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, reference, *, numerical=False, scale=None):
    tolerance = 16 * np.finfo(actual.dtype).eps
    if numerical and actual.dtype == np.float64:
        tolerance = 32 * np.finfo(np.float64).eps ** (4 / 5)
    reference = np.asarray(reference, dtype=np.float64)
    bound = tolerance * (1 + (np.abs(reference) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def reference_fold(angle, dtype):
    return np.array([[[0, 0, 0], [2, 0, 0], [0.5, 2, 0], [1.5, -np.cos(angle), -np.sin(angle)]]], dtype=dtype)


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _angle(points):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    radial = left - start
    radial -= axis * (axis * radial).sum(axis=-1, keepdims=True)
    target = start - right
    return np.arctan2((target * np.cross(axis, radial)).sum(axis=-1), (target * radial).sum(axis=-1))


def _derivative(function, points, direction):
    step = np.finfo(np.float64).eps ** 0.2
    delta = step * direction
    near = function(points + delta) - function(points - delta)
    far = function(points + 2 * delta) - function(points - 2 * delta)
    return (8 * near - far) / (12 * step)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('damped', [False, True])
def test_shared_virtual_work(dtype, count, damped):
    mesh = np.array([[0, 0, 0], [2, 0.5, 0], [0.25, 1.75, 0.5], [1, -1, 1],
                     [2.5, 2, -0.5], [-1.5, 1, -0.25], [4, 4, 4]])
    hinges = np.array([[0, 1, 2, 3], [1, 2, 0, 4], [2, 0, 1, 5]])
    rng = np.random.default_rng(1403)
    position = (mesh + rng.uniform(-0.1, 0.1, (count, *mesh.shape))).astype(dtype)
    velocity = rng.uniform(-0.75, 0.75, position.shape).astype(dtype)
    fixed = (np.arange(count)[:, None] + np.arange(len(mesh))) % 3 == 0
    old = np.linspace(-0.25, 0.25, count, dtype=dtype)[:, None]
    stiffness = np.array([1.25, 0.75, 2.0], dtype=dtype)
    damping = np.array([0.5, 0.25, 1.0], dtype=dtype) * damped
    result = cloth_crease_history(position, velocity, hinges, old, [-0.375, -1.5, -0.5],
                                  [0.25, 1.5, 0.625], stiffness, damping, fixed)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert all(field.shape == (count, len(hinges)) for field in result[:7] + (result.valid,))
    assert result.node_force.shape == result.reaction.shape == position.shape
    points = position[:, hinges].astype(np.float64)
    assert result.force.shape == points.shape
    speeds = velocity[:, hinges].astype(np.float64)
    angle = _angle(points)
    rate = _derivative(_angle, points, speeds)
    trial = _wrap(angle - old.astype(np.float64))
    plastic = np.maximum(trial - [0.25, 1.5, 0.625], 0) + np.minimum(trial + [0.375, 1.5, 0.5], 0)
    rest = _wrap(old.astype(np.float64) + plastic)
    elastic = _wrap(angle - rest)
    reference_check(result.angle, angle)
    reference_check(result.angular_velocity, rate, numerical=True)
    reference_check(result.rest_angle, rest)
    reference_check(result.plastic_increment, plastic)
    reference_check(result.elastic_angle, elastic)
    reference_check(result.dissipation, damping * rate**2, numerical=True)

    def energy(displaced):
        return 0.5 * stiffness * _wrap(_angle(displaced) - rest)**2

    reference_check(result.energy, energy(points))
    directions = np.eye(12).reshape(12, 1, 1, 4, 3)
    forces = -_derivative(energy, points, directions)
    forces -= damping * rate * _derivative(_angle, points, directions)
    forces = np.moveaxis(forces, 0, -1).reshape(points.shape)
    reference_check(result.force, forces, numerical=True)
    assembled = np.zeros(position.shape)
    magnitude = np.zeros_like(assembled)
    for row, indices in enumerate(hinges):
        for corner, node in enumerate(indices):
            assembled[:, node] += forces[:, row, corner]
            magnitude[:, node] += abs(forces[:, row, corner])
    reference_check(result.node_force, assembled, numerical=True, scale=magnitude)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[:, -1], 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_continuous_unloading(dtype, sign):
    history = np.zeros((1, 1), dtype=dtype)
    for angle, permanent in [(0.125, 0), (1, 0.75), (0.875, 0.75), (0.625, 0.75),
                             (-0.5, -0.25), (-0.125, -0.25), (-0.375, -0.25)]:
        position = reference_fold(sign * angle, dtype)
        previous = history.copy()
        result = cloth_crease_history(position, np.zeros_like(position), HINGE, history, -0.25, 0.25, 2)
        np.testing.assert_array_equal(history, previous)
        strain = sign * (angle - permanent)
        reference_check(result.rest_angle, sign * permanent)
        reference_check(result.elastic_angle, strain)
        reference_check(result.energy, strain**2)
        reference_check(result.force[0, 0, 2], [0, 0, strain])
        if abs(angle - permanent) < 0.25:
            np.testing.assert_array_equal(result.rest_angle, previous)
            np.testing.assert_array_equal(result.plastic_increment, 0)
        history = result.rest_angle


@pytest.mark.parametrize('sign', [-1, 1])
def test_wrap_history(dtype, sign):
    position = reference_fold(-sign * 2.75, dtype)
    result = cloth_crease_history(position, position * 0, HINGE, sign * 3, -0.125, 0.125)
    reference_check(result.plastic_increment, sign * (2 * np.pi - 5.875))
    reference_check(result.rest_angle, -sign * 2.875)
    reference_check(result.elastic_angle, sign * 0.125)
    reference_check(result.force[0, 0, 2], [0, 0, sign * 0.0625])


@pytest.mark.parametrize('sign', [-1, 1])
def test_elastic_across_cut(dtype, sign):
    position = reference_fold(-sign * 3, dtype)
    velocity = np.zeros_like(position)
    velocity[0, 3, 1:] = [-position[0, 3, 2], position[0, 3, 1]]
    result = cloth_crease_history(position, velocity, HINGE, sign * 3, -0.5, 0.5, damping=0.25)
    np.testing.assert_array_equal(result.rest_angle, sign * 3)
    np.testing.assert_array_equal(result.plastic_increment, 0)
    reference_check(result.elastic_angle, sign * (2 * np.pi - 6))
    reference_check(result.angular_velocity, 1)
    reference_check(result.force[0, 0, 2, 2], 0.5 * (sign * (2 * np.pi - 6) + 0.25))


def test_yield_endpoints(dtype):
    position = reference_fold(0, dtype).repeat(2, axis=0)
    history = np.array([[0.25], [-0.5]], dtype=dtype)
    result = cloth_crease_history(position, position * 0, HINGE, history, -0.25, 0.5)
    np.testing.assert_array_equal(result.rest_angle, history)
    np.testing.assert_array_equal(result.plastic_increment, 0)
    np.testing.assert_array_equal(result.elastic_angle, -history)
    np.testing.assert_array_equal(result.force[:, 0, 2, 2], [-0.125, 0.25])


def test_cusp_and_zero_yield(dtype):
    position = reference_fold(0, dtype)
    position[0, 3, 1] = 1
    result = cloth_crease_history(position, position * 0, HINGE, 0, 0, 0)
    for field in (result.angle, result.rest_angle, result.plastic_increment):
        np.testing.assert_array_equal(field, dtype(np.pi))
    for field in (result.energy, result.force, result.node_force):
        np.testing.assert_array_equal(field, 0)


def test_mask_and_collapsed_faces(dtype):
    position = np.repeat(reference_fold(0, dtype), 6, axis=0)
    position[0, 1] = position[0, 0]
    position[1, 2] = [1, 0, 0]
    position[2, 3] = [1, 0, 0]
    position[3, 2] = [1, np.finfo(dtype).eps / 2, 0]
    position[4] = np.nan
    velocity = np.zeros_like(position)
    velocity[:-1] = np.nan
    history = np.arange(1, 7, dtype=dtype)[:, None] / 8
    with np.errstate(all='raise'):
        result = cloth_crease_history(position, velocity, HINGE, history, -0.25, 0.5,
                                      active=(np.arange(6) != 4)[:, None])
    np.testing.assert_array_equal(result.valid[:, 0], [False] * 5 + [True])
    np.testing.assert_array_equal(result.rest_angle[:-1], history[:-1])
    np.testing.assert_array_equal(result.rest_angle[-1], 0.25)
    for field in result[:2] + result[3:-1]:
        np.testing.assert_array_equal(field[:-1], 0)


def test_pure_damping_and_prescribed_motion(dtype):
    position = reference_fold(0, dtype)
    velocity = np.zeros_like(position)
    velocity[0, 3, 2] = -2
    result = cloth_crease_history(position, velocity, HINGE, 0, -1, 1, 0, 3, fixed=True)
    np.testing.assert_array_equal(result.angular_velocity, 2)
    np.testing.assert_array_equal(result.dissipation, 12)
    np.testing.assert_array_equal(result.node_force[0, :, 2], [-3.75, -5.25, 3, 6])
    np.testing.assert_array_equal(result.reaction, -result.node_force)
    assert (result.node_force * velocity).sum() == -12


def test_rigid_motion(dtype):
    position = reference_fold(0, dtype)
    velocity = np.cross(np.array([1, -2, 3], dtype=dtype), position) + 4
    result = cloth_crease_history(position, velocity, HINGE, 0, -1, 1, damping=2)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)


def test_empty_topology(dtype):
    position = reference_fold(1, dtype)
    result = cloth_crease_history(position, position, HINGE[:0], 0, -1, 1)
    assert result.force.shape == (1, 0, 4, 3)
    assert result.rest_angle.shape == (1, 0)
    np.testing.assert_array_equal(result.node_force, 0)


HINGES = np.array([[0, 1, 2, 3], [0, 1, 4, 5], [1, 2, 0, 4]])
MESH = np.array([[0, 0, 0], [2, 0, 0], [.5, 2, 0], [1.5, -1, 0],
                 [2.5, 2, -.5], [-1.5, -1, -.25], [4, 4, 4]], np.float32)
TOL = 16 * np.finfo(np.float32).eps


def kernel_fold(count, angle):
    position = np.tile(MESH, (count, 1, 1))
    position[:, 3, 1] = -np.cos(angle)
    position[:, 3, 2] = -np.sin(angle)
    return position


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def program(request, tmp_path_factory):
    from neuron_sim.cloth.core.cloth_crease_history import kernel
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    built = kernel.build(len(MESH), HINGES)
    assert built.sbuf_peak <= CAPACITY
    assert built.reads == ('position', 'velocity', 'rest_angle', 'yield_min', 'yield_max',
                           'stiffness', 'damping', 'fixed', 'active')
    if request.param == 'level1':
        def launch(*inputs):
            with simulator_only():
                return built.simulate_batch(*inputs)
        return built, launch

    folder = tmp_path_factory.mktemp('crease')
    position = kernel_fold(128, np.linspace(-2., 2., 128))
    data = kernel.prepare(position, position * .25, HINGES, .125, -.25, .25)
    args = next(built.batches(data))
    first, replay = _compile(built, args, folder)
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    paths = [folder / 'sg00' / f'value_output_{index}-birsim.npy' for index in range(1, len(built.writes))]

    def launch(*inputs):
        for path in paths:
            path.unlink()
        return replay(inputs), *(np.load(path) for path in paths)

    for original, repeated in zip(first, launch(*args), strict=True):
        np.testing.assert_array_equal(repeated, original, strict=True)
    return built, launch


def kernel_check(actual, reference, data):
    np.testing.assert_array_equal(actual.valid, reference.valid, strict=True)
    np.testing.assert_array_equal(actual.reaction, np.where(data.fixed[..., None], -actual.node_force, 0.))
    invalid = ~reference.valid
    np.testing.assert_array_equal(actual.rest_angle[invalid], data.rest_angle[invalid])
    summed = np.zeros(data.position.shape, np.float64)
    np.add.at(summed, (slice(None), HINGES), abs(reference.force))
    for name in reference._fields[:-1]:
        result, expected = getattr(actual, name), getattr(reference, name)
        assert result.shape == expected.shape and result.dtype == expected.dtype == np.float32
        if name in ('node_force', 'reaction'):
            scale = summed
            np.testing.assert_array_equal(result[:, -1], 0.)
        else:
            scale = abs(expected.astype(np.float64))
            if name != 'rest_angle':
                np.testing.assert_array_equal(result[invalid], 0.)
        error = abs(result.astype(np.float64) - expected)
        ratio = error / (TOL * (1 + scale))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, result[worst], expected[worst])


def _run(program, position, rest=0., velocity=None, **material):
    from neuron_sim.cloth.core.cloth_crease_history import kernel

    built, launch = program
    if velocity is None:
        velocity = np.zeros_like(position)
    args = position, velocity, HINGES, rest, material.pop('yield_min', -.25), material.pop('yield_max', .25)
    data = kernel.prepare(*args, **material)
    reference = numpy_ref(*args, **material)
    batches = []
    for inputs in built.batches(data):
        outputs = launch(*inputs)
        assert np.isin(outputs[-1], [0., 1.]).all()
        batches.append(outputs)
    fields = []
    for name, chunks in zip(built.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(chunks).reshape(-1, *host.shape[1:])
        fields.append(physical[:data.nenv].astype(host.dtype, copy=False))
    actual = kernel.ClothCreaseHistory(*fields)
    kernel_check(actual, reference, data)
    return actual


@pytest.mark.parametrize('sign', [-1, 1])
def test_load_unload_reverse(program, sign):
    history = np.zeros((1, 3), np.float32)
    for angle, permanent in ((.125, 0), (1., .75), (.875, .75), (.625, .75), (-.5, -.25), (-.125, -.25)):
        current = _run(program, kernel_fold(1, sign * angle), history, stiffness=2.)
        np.testing.assert_allclose(current.rest_angle[0, 0], sign * permanent, atol=TOL, rtol=TOL)
        if abs(angle - permanent) < .25:
            assert current.rest_angle[0, 0] == history[0, 0]
        history = current.rest_angle


def test_cut_and_cusp(program):
    position = kernel_fold(7, [-2.75, 2.75, -3., 3., 0., 0., 0.])
    position[4, 3, 1] = 1
    history = np.array([3., -3., 3., -3., 0., .25, -.25], np.float32)[:, None]
    result = _run(program, position, history)
    assert result.angle[4, 0] == np.float32(np.pi)
    np.testing.assert_array_equal(result.plastic_increment[5:, 0], 0.)


def test_frame_collapse_and_recovery(program):
    position = kernel_fold(7, .9)
    before = _run(program, position)
    damaged = position.copy()
    damaged[0, 1] = damaged[0, 0]
    damaged[1, 2] = damaged[2, 3] = [1, 0, 0]
    damaged[3, 2] = [1, np.finfo(np.float32).eps / 2, 0]
    damaged[4] = np.nan
    active = np.ones((7, 3), bool)
    active[4] = False
    active[5, 0] = False
    speed = np.zeros_like(position)
    speed[4] = speed[5, 3] = np.nan
    middle = _run(program, damaged, before.rest_angle, speed, active=active, damping=.5)
    np.testing.assert_array_equal(middle.valid[:, 0], [False] * 6 + [True])
    after = _run(program, kernel_fold(7, -.6), middle.rest_angle)
    assert after.valid.all()


@pytest.mark.simulator
@pytest.mark.parametrize('vertex', [1, 3])
def test_shared_edge_and_tail(program, vertex):
    from neuron_sim.cloth.core.cloth_crease_history import kernel

    rng = np.random.default_rng(114)
    position = (MESH + rng.uniform(-.1, .1, (129, *MESH.shape))).astype(np.float32)
    velocity = rng.uniform(-.75, .75, position.shape).astype(np.float32)
    params = dict(fixed=(np.arange(129)[:, None] + np.arange(len(MESH))) % 3 == 0,
                  stiffness=[1.25, .75, 2.], damping=[.5, .25, 1.], yield_min=[-.375, -1.5, -.5],
                  yield_max=[.25, 1.5, .625])
    history = np.linspace(-.25, .25, 129, dtype=np.float32)[:, None]
    before = _run(program, position, history, velocity, **params)
    position[-1, vertex] += [.5, 1, -.25]
    after = _run(program, position, history, velocity, **params)
    for first, second in zip(before, after, strict=True):
        np.testing.assert_array_equal(first[:-1], second[:-1])
    np.testing.assert_array_equal(before.angle[-1] != after.angle[-1], (HINGES == vertex).any(axis=1))
    built, launch = program
    data = kernel.prepare(position, velocity, HINGES, history, **params)
    _, tail = built.batches(data)
    original = launch(*tail)
    for field in tail:
        field[1:] = 0
    for first, second in zip(original, launch(*tail), strict=True):
        np.testing.assert_array_equal(first[0], second[0])


def test_prescribed_motion(program):
    position = kernel_fold(7, 0.)
    velocity = np.zeros_like(position)
    velocity[:, 3, 2] = -2
    result = _run(program, position, velocity=velocity, fixed=True, stiffness=0., damping=3.)
    np.testing.assert_array_equal(result.reaction, -result.node_force)
    np.testing.assert_allclose(result.dissipation[:, 0], 12., atol=TOL, rtol=TOL)


@pytest.mark.simulator
def test_level1_public_batches():
    from neuron_sim.cloth.core.cloth_crease_history import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = kernel_fold(257, np.linspace(-1., 1., 257))
    args = position, np.zeros_like(position), HINGES, 0., -.25, .25
    with simulator_only(), patch.object(
        Kernel, 'simulate_batch', autospec=True, side_effect=Kernel.simulate_batch
    ) as run:
        actual = kernel.cloth_crease_history(*args, G=2)
    assert run.call_count == 2
    kernel_check(actual, numpy_ref(*args), kernel.prepare(*args))
