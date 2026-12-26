"""Independent volume and inertial-coordinate checks for moving-frame loads.

Moving-frame NKI and trn2 checks against the reference and an analytic tetrahedron.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.loads.fem_rotating_frame.reference import fem_rotating_frame
from neuron_sim.fem.loads.fem_rotating_frame.reference import fem_rotating_frame as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio) <= 1


def skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def quadrature(reference, tets, density, position, velocity, origin, acceleration, omega, alpha, valid, center):
    shape = (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5)
    loads = np.zeros((4, *position.shape))
    forces = np.zeros((4, len(position), 3))
    moments = np.zeros_like(forces)
    for env, elem in zip(*np.nonzero(valid), strict=True):
        nodes = tets[elem]
        volume = abs(np.linalg.det(np.column_stack((reference[nodes], np.ones(4))))) / 6
        points = shape @ position[env, nodes]
        speeds = shape @ velocity[env, nodes]
        radius = points - origin[env]
        spin = omega[env]
        fields = np.stack((
            np.broadcast_to(-acceleration[env], points.shape),
            (spin @ spin) * radius - np.outer(radius @ spin, spin),
            2 * speeds @ skew(spin),
            radius @ skew(alpha[env]),
        ))
        weighted = fields * (density[env, elem] * volume / 4)
        local = shape.T @ weighted
        for corner, node in enumerate(nodes):
            loads[:, env, node] += local[:, corner]
        forces[:, env] += weighted.sum(axis=1)
        moments[:, env] += np.cross(points - center[env], weighted).sum(axis=1)
    return loads, forces, moments


@pytest.mark.parametrize('mode, nenv', [
    ('stationary', 1), ('translation', 1), ('steady', 1), ('angular', 1),
    ('relative', 7), ('combined', 129),
])
def test_volume_integrals(dtype, mode, nenv):
    rng = np.random.default_rng(2906)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 1, 1], [2, 2, 2]], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [2, 1, 3, 4]])
    density = rng.uniform(.3, 2, (nenv, 2)).astype(dtype)
    position = reference + rng.uniform(-.4, .4, (nenv, *reference.shape)).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    origin, acceleration, omega, alpha, center = rng.uniform(-1, 1, (5, nenv, 3)).astype(dtype)
    if mode not in ('translation', 'combined'):
        acceleration.fill(0)
    if mode not in ('steady', 'relative', 'combined'):
        omega.fill(0)
    if mode not in ('angular', 'combined'):
        alpha.fill(0)
    if mode == 'steady':
        velocity.fill(0)
    valid = rng.random((nenv, 2)) > .25
    valid[0] = True
    fixed = rng.random(position.shape) < .3
    fixed[:, 1] = True
    args = reference, tets, density, position, velocity, origin, acceleration, omega, alpha, valid
    loads, forces, moments = quadrature(*(value.astype(np.float64) if value.dtype.kind == 'f' else value
                                          for value in (*args, center)))
    result = fem_rotating_frame(*args, fixed, center)
    for field in result:
        assert field.dtype == dtype
        assert np.isfinite(field).all()
        if mode == 'stationary':
            np.testing.assert_array_equal(field, 0)
    arms = position.astype(np.float64) - center[:, None]
    for field, expected, force, moment in zip(result[:4], loads, forces, moments, strict=True):
        reference_check(field, expected)
        reference_check(field.sum(axis=1), force, np.abs(expected).sum(axis=1))
        reference_check(np.cross(arms.astype(dtype), field).sum(axis=1), moment,
                        np.abs(np.cross(arms, expected)).sum(axis=1))
        np.testing.assert_array_equal(field[:, -1], 0)
        if not expected.any():
            np.testing.assert_array_equal(field, 0)
    total = loads.sum(axis=0)
    scale = np.abs(loads).sum(axis=0)
    reference_check(result.total_load, total, scale)
    reference_check(result.free_load, np.where(fixed, 0, total), scale)
    reference_check(result.reaction, np.where(fixed, -total, 0), scale)
    np.testing.assert_array_equal(result.free_load[fixed], 0)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    reference_check(result.force, forces.sum(axis=0), scale.sum(axis=1))
    reference_check(result.moment, moments.sum(axis=0), np.abs(np.cross(arms, loads)).sum(axis=(0, 2)))
    power = (velocity * result.coriolis).sum(axis=(1, 2))
    reference_check(power, np.zeros(nenv), np.abs(velocity * loads[2]).sum(axis=(1, 2)))


@pytest.fixture
def single(dtype):
    return np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=dtype), np.array([[0, 1, 2, 3]])


def test_inertial_trajectory(single):
    """Differentiate X(t) = C(t) + Rz(pi/2 + 2t - 3t²/2) r(t) at zero."""
    reference, tets = single
    position = reference[None] + np.array([1, 2, 3], dtype=reference.dtype)
    velocity = np.roll(position, 1, axis=-1)
    radius = position[0].astype(np.float64) - [2, -1, 4]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    first = np.diag([-2, -2, 0])
    second = np.array([[3, 4, 0], [-4, 3, 0], [0, 0, 0]])
    relative_acc = np.array([3, -2, 1])
    world_acc = [4, 1, -2] + radius @ second.T + 2 * velocity[0] @ first.T + rotation @ relative_acc
    fictitious = relative_acc - world_acc @ rotation
    expected = (np.eye(4) + 1) @ fictitious
    result = fem_rotating_frame(reference, tets, 20, position, velocity, [2, -1, 4], [1, -4, -2],
                                [0, 0, 2], [0, 0, -3], fixed=[True, False, True, False])
    np.testing.assert_array_equal(result.total_load[0], expected)
    np.testing.assert_array_equal(result.moment[0], np.cross(radius, expected).sum(axis=0))
    np.testing.assert_array_equal(result.reaction[0, ::2], -expected[::2])
    np.testing.assert_array_equal(result.free_load[0, 1::2], expected[1::2])


def test_coriolis_direction_and_consistent_weights(single):
    reference, tets = single
    velocity = np.zeros_like(reference)[None]
    velocity[0, 1, 0] = 1
    zero = np.zeros(3)
    result = fem_rotating_frame(reference, tets, 20, reference[None], velocity, zero, zero, [0, 0, 1], zero)
    expected = np.zeros_like(velocity)
    expected[0, :, 1] = [-2, -4, -2, -2]
    np.testing.assert_array_equal(result.coriolis, expected)
    assert not np.array_equal(result.coriolis, -expected)


@pytest.mark.parametrize('empty', [True, False])
def test_inactive_mesh(single, empty):
    reference, tets = single
    state = reference[None]
    vector = [1, 2, 3]
    result = fem_rotating_frame(reference, tets[:0] if empty else tets, np.nan, state, state,
                                vector, vector, vector, vector, valid=False, fixed=True)
    for field in result:
        np.testing.assert_array_equal(field, 0)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [1.2, 1.6, 1.1], [-1, 0, 1]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 1, 3, 4]])


def state(nenv, step):
    rng = np.random.default_rng(1290 + step)
    position = REFERENCE + rng.uniform(-.3, .3, (nenv, *REFERENCE.shape)).astype(np.float32)
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    origin, acceleration, omega, alpha, center = rng.uniform(-1, 1, (5, nenv, 3)).astype(np.float32)
    direction = np.where((np.arange(nenv) + step) % 2, -1, 1)
    omega[:, 2] = direction * .8
    alpha[:, 0] = -direction * .6
    fixed = rng.random(position.shape) < .3
    fixed[:, 1, 0] = direction > 0
    fixed[:, 1, 1] = direction < 0
    fixed[:, 3] = True
    valid = rng.random((nenv, len(TETS))) > .2
    valid[[0, -1]] = True
    density = rng.uniform(.3, 2, valid.shape).astype(np.float32)
    density[~valid] = np.nan
    return dict(density=density, position=position, velocity=velocity, origin=origin, acceleration=acceleration,
                omega=omega, alpha=alpha, valid=valid, fixed=fixed, moment_origin=center)


def kernel_check(actual, expected, scale=None):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    reference = expected.astype(np.float64)
    if scale is None:
        scale = abs(reference)
    ratio = abs(actual - reference) / (16 * np.finfo(np.float32).eps * (1 + scale))
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return float(ratio.max())


def compare(actual, expected, data):
    scales = np.abs(np.asarray(expected[:4], np.float64)).sum(axis=0)
    arms = data.position.astype(np.float64) - data.moment_origin[:, None]
    moment_scale = abs(np.cross(arms, expected.total_load)).sum(axis=1)
    bounds = [None] * 4 + [scales] * 3 + [abs(expected.total_load.astype(np.float64)).sum(axis=1), moment_scale]
    for value, ref, bound in zip(actual, expected, bounds, strict=True):
        kernel_check(value, ref, bound)
    np.testing.assert_array_equal(actual.free_load[data.fixed], 0)
    np.testing.assert_array_equal(actual.reaction[~data.fixed], 0)
    np.testing.assert_array_equal(actual.reaction[data.fixed], -actual.total_load[data.fixed])
    np.testing.assert_array_equal(actual.free_load[~data.fixed], actual.total_load[~data.fixed])


@pytest.fixture(params=['nki', 'trn2'])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame
    from neuron_sim.runtime.conv import CAPACITY

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
        launches = count()

    def execute(kernel, args, reference=REFERENCE, tets=TETS):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        data = kernel.inputs(**args)
        expected = numpy_ref(reference, tets, **args)
        if request.param == 'nki':
            actual = kernel.run(**args)
        else:
            batches = []
            for inputs in kernel.batches(data):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, output = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
                counts = compiler['instruction_counts'](folder)
                assert Path(neff).stat().st_size and counts.get('TENSOR_TENSOR', 0)
                width = 128 * kernel.G
                for tile, ref in zip(output, expected, strict=True):
                    rows = kernel.nodes if ref.ndim == 3 else 1
                    assert tile.shape == (128, kernel.G, rows, 3)
                batches.append([tile.reshape(width, *ref.shape[1:])
                                for tile, ref in zip(output, expected, strict=True)])
            assert len(batches) == (data.nenv + width - 1) // width
            fields = (np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True))
            actual = frame.FemRotatingFrame(*fields)
        compare(actual, expected, data)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_states(run, nenv):
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame

    kernel = frame.build(REFERENCE, TETS)
    first, second = state(nenv, 0), state(nenv, 1)
    before = run(kernel, first)
    after = run(kernel, second)
    stale = numpy_ref(REFERENCE, TETS, **(second | {'velocity': first['velocity']}))
    with pytest.raises(AssertionError):
        kernel_check(after.coriolis, stale.coriolis)
    with pytest.raises(AssertionError):
        kernel_check(after.coriolis, -numpy_ref(REFERENCE, TETS, **second).coriolis)
    for old, new in zip(before, after, strict=True):
        assert not np.array_equal(old, new)
    for field in after[:7]:
        np.testing.assert_array_equal(field[:, -1], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('mode', ['translation', 'centrifugal', 'coriolis', 'euler'])
def test_analytic(run, mode):
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame

    reference, tets = REFERENCE[:4], TETS[:1]
    position = reference[None].copy()
    velocity = np.zeros_like(position)
    acceleration = omega = alpha = [0, 0, 0]
    if mode == 'translation':
        acceleration = [1, -2, 3]
    if mode in ('centrifugal', 'coriolis'):
        omega = [0, 0, 1]
    if mode == 'coriolis':
        position.fill(0)
        velocity[0, 1, 0] = 1
    if mode == 'euler':
        alpha = [0, 0, -1]
    args = dict(density=20, position=position, velocity=velocity, origin=[0, 0, 0], acceleration=acceleration,
                omega=omega, alpha=alpha, fixed=[True, False, True, False])
    result = run(frame.build(reference, tets), args, reference, tets)
    for name in result._fields[:4]:
        np.testing.assert_array_equal(getattr(result, name), result.total_load if mode == name else 0)
    if mode == 'coriolis':
        np.testing.assert_array_equal(result.coriolis[0, :, 1], [-2, -4, -2, -2])


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail_isolation(run):
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame

    kernel = frame.build(REFERENCE, TETS)
    args = state(129, 0)
    before = run(kernel, args)
    for name, value in state(129, 1).items():
        args[name][-1] = value[-1]
    after = run(kernel, args)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
        assert not np.array_equal(old[-1], new[-1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('empty', [False, True])
def test_inactive(run, empty):
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame

    tets = TETS[:0] if empty else TETS
    args = state(7, 0) | dict(valid=False, density=np.nan, fixed=True)
    result = run(frame.build(REFERENCE, tets), args, REFERENCE, tets)
    for field in result:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
def test_empty_mesh_refused():
    from neuron_sim.fem.loads.fem_rotating_frame import kernel as frame

    with pytest.raises(ValueError, match='no nodes'):
        frame.build(np.zeros((0, 3), np.float32), np.zeros((0, 4), np.int64))
