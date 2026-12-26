"""Simulator versus the float32 reference and an analytic unit tet, then actual trn2 instruction simulation including physical padding."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.material.fem_tangent_action.reference import fem_tangent_action
from neuron_sim.fem.material.fem_tangent_action.reference import fem_tangent_action as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    reference = np.array([
        [0.1, -0.2, 0.3], [1.3, 0, 0.2], [0.3, 1, 0.4], [0, 0.2, 1.5], [0.2, 0, -0.8], [2, 2, 2],
    ], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    rng = np.random.default_rng(2026)
    shape = (count, *reference.shape)
    position = (reference + rng.normal(0, 0.16, shape)).astype(dtype)
    direction = rng.normal(0, 0.22, shape).astype(dtype)
    return reference, tets, position, direction, np.array([1.5, 0.8], dtype), np.array([0.6, 1.1], dtype)


def _compare(actual, expected, scale=None):
    assert actual.shape == expected.shape
    magnitude = np.abs(expected) if scale is None else scale
    factor = 16 if actual.dtype == np.float32 else 128
    limit = factor * np.finfo(actual.dtype).eps * (1 + magnitude)
    ratio = np.max(np.abs(actual - expected) / limit)
    assert ratio <= 1, ratio
    return ratio


def _state(reference, position, lam, mu):
    affine = np.column_stack((reference, np.ones(4)))
    basis = np.linalg.solve(affine, np.eye(4))[:3]
    gradient = position.T @ basis.T
    strain = (gradient.T @ gradient - np.eye(3)) / 2
    second = lam * strain.trace() * np.eye(3) + 2 * mu * strain
    first = gradient @ second
    volume = abs(np.linalg.det(affine)) / 6
    return gradient, strain, second, first, -volume * basis.T @ first.T


def _centered(reference, position, direction, lam, mu):
    """Two centered stencils cancel the cubic term of the StVK force exactly."""
    samples = [_state(reference, position + step * direction, lam, mu) for step in (-1, -0.5, 0.5, 1)]
    return [
        (8 * (right - left) - (high - low)) / 6
        for low, left, right, high in zip(*samples, strict=True)
    ]


def _local_matrix(reference, position, lam, mu):
    affine = np.column_stack((reference, np.ones(4)))
    normals = np.linalg.inv(affine)[:3].T
    gradient, _, second, _, _ = _state(reference, position, lam, mu)
    mapped = normals @ gradient.T
    blocks = np.kron(normals @ second @ normals.T, np.eye(3))
    blocks += mu * np.kron(normals @ normals.T, gradient @ gradient.T)
    blocks += lam * np.outer(mapped, mapped)
    blocks += mu * np.einsum('aj,bi->aibj', mapped, mapped).reshape(12, 12)
    return -abs(np.linalg.det(affine)) / 6 * blocks


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mask', ['free', 'nodes', 'components'])
def test_shared_face(dtype, count, mask):
    args = _case(dtype, count)
    reference, tets, position, direction, lam, mu = args
    envs = np.arange(count)
    valid = np.column_stack((envs % 4 != 1, envs % 4 != 2))
    fixed = np.zeros_like(position, dtype=bool)
    if mask == 'nodes':
        fixed[envs, envs % 5] = True
    elif mask == 'components':
        fixed[envs, envs % 5, envs % 3] = True
    direction[fixed] = np.nan
    result = fem_tangent_action(*args, valid, fixed[..., 0] if mask == 'nodes' else fixed)
    assert all(field.dtype == dtype for field in result)
    for field in result[:5]:
        np.testing.assert_array_equal(field[~valid], 0)
    np.testing.assert_array_equal(result.action[fixed], 0)
    np.testing.assert_array_equal(result.nodal_force[:, 5], 0)
    tensors = [np.zeros((count, 2, 3, 3)) for _ in range(4)]
    local = np.zeros((count, 2, 4, 3))
    assembled = np.zeros(position.shape)
    scale = np.zeros_like(assembled)
    free = np.where(fixed, 0, direction).astype(float)
    for env, elem in zip(*np.nonzero(valid), strict=True):
        nodes = tets[elem]
        rest = reference[nodes].astype(float)
        current = position[env, nodes].astype(float)
        delta = free[env, nodes]
        material = float(lam[elem]), float(mu[elem])
        samples = _centered(rest, current, delta, *material)
        for target, sample in zip([*tensors, local], samples, strict=True):
            target[env, elem] = sample
        matrix = _local_matrix(rest, current, *material)
        forces = (matrix @ delta.ravel()).reshape(4, 3)
        _compare(forces, samples[-1])
        assembled[env, nodes] += forces
        scale[env, nodes] += abs(forces)
    for actual, expected in zip(result[:5], [*tensors, local], strict=True):
        _compare(actual, expected)
    _compare(result.nodal_force, assembled, scale)
    _compare(result.action, np.where(fixed, 0, assembled), scale)


@pytest.mark.parametrize('mode', ['translation', 'shear', 'scaling', 'inverted', 'collapsed', 'zero'])
def test_affine(dtype, mode):
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(dtype)
    tets = np.arange(4)[None]
    gradient = np.array([[1, 0.5, 0], [-0.25, 1, 0.5], [0, 0, 1]], dtype)
    change = np.array([[0, 0.25, 0], [0, 0, -0.5], [0, 0, 0]], dtype)
    if mode == 'scaling':
        gradient = np.diag(np.array([1.5, 0.75, 2], dtype))
        change = np.diag(np.array([0.5, -0.25, 0.125], dtype))
    elif mode in ('inverted', 'collapsed'):
        gradient[2, 2] = -1 if mode == 'inverted' else 0
    elif mode in ('zero', 'translation'):
        change.fill(0)
    position = reference @ gradient.T
    direction = reference @ change.T + dtype(mode == 'translation')
    result = fem_tangent_action(
        reference, tets, position[None], direction[None], np.array([2], dtype), np.ones(1, dtype),
    )
    np.testing.assert_array_equal(result.delta_gradient[0, 0], change)
    if mode in ('translation', 'zero'):
        for field in result:
            np.testing.assert_array_equal(field, 0)
    expected = _centered(reference.astype(float), position.astype(float), direction.astype(float), 2, 1)
    for actual, target in zip(result[:5], expected, strict=True):
        _compare(actual[0, 0], target)
    _compare(result.action[0], expected[-1])


def test_invalid_poison(dtype):
    args = _case(dtype, 2)
    _, _, position, direction, lam, mu = args
    position[:, 4] = np.inf
    direction[:, 4] = np.nan
    lam[1] = mu[1] = np.inf
    with np.errstate(all='raise'):
        result = fem_tangent_action(*args, valid=np.array([True, False]))
    for field in result:
        assert np.isfinite(field).all()
    for field in result[:5]:
        np.testing.assert_array_equal(field[:, 1], 0)
    np.testing.assert_array_equal(result.action[:, 4], 0)
    assert np.any(result.action[:, :4])


@pytest.mark.parametrize('valid,fixed', [(False, False), (True, True)])
def test_no_response(dtype, valid, fixed):
    for field in fem_tangent_action(*_case(dtype), valid, fixed):
        np.testing.assert_array_equal(field, 0)


def test_singular_reference_even_if_masked(dtype):
    args = _case(dtype)
    args[0][4] = args[0][2]
    with pytest.raises(ValueError, match='volume'):
        fem_tangent_action(*args, valid=False)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
                      [-.75, .25, .125], [2, 3, 4]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 1, 3, 4], [0, 5, 2, 3]], np.int32)
FIELDS = ('delta_gradient', 'delta_strain', 'delta_second_piola', 'delta_first_piola',
          'element_force', 'nodal_force', 'action')


def frame(count):
    rng = np.random.default_rng(120 + count)
    shape = (count, *REFERENCE.shape)
    position = REFERENCE + rng.normal(0, .085, shape).astype(np.float32)
    direction = rng.normal(0, .12, shape).astype(np.float32)
    fixed = rng.random(shape) < .18
    valid = rng.random((count, len(TETS))) > .25
    valid[-1] = True
    fixed[-1] = False
    fixed[-1, 2, 1] = True
    if count >= 6:
        direction[0] = [1, -.75, .25]
        fixed[0] = False
        valid[0] = True
        position[1, :, 2] = 0
        position[2, :, 0] *= -1
        valid[3] = False
        fixed[4] = True
        valid[5, 2] = False
        position[5, 5] = np.nan
        direction[5, 5] = np.inf
    if count >= 10:
        for values in (position, direction, valid, fixed):
            values[6:9] = values[-1]
        direction[7, 3, 0] += .25
        position[8, 1, 2] -= .375
    direction[fixed] = np.nan
    return position, direction, np.array([1.5, .8, 1.1], np.float32), np.array([.7, .6, .9], np.float32), valid, fixed


def check_field(name, actual, expected, tets, valid, fixed):
    target = getattr(expected, name)
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    assert np.isfinite(actual).all()
    scale = np.abs(target.astype(np.float64))
    if name in ('nodal_force', 'action'):
        scale.fill(0)
        np.add.at(scale, (slice(None), tets), np.abs(expected.element_force.astype(np.float64)))
        np.testing.assert_array_equal(actual[scale == 0], 0)
        if name == 'action':
            np.testing.assert_array_equal(actual[fixed], 0)
    else:
        np.testing.assert_array_equal(actual[~valid], 0)
    ratio = np.abs(actual.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 1, (name, worst, actual[worst], target[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2), (4096, 1)])
def test_runtime_frames(count, group):
    from neuron_sim.fem.material.fem_tangent_action import kernel

    program = kernel.build(REFERENCE, TETS, G=group)
    args = frame(count)
    previous = None
    for step in range(3):
        if step == 1:
            args[1][-1, 3, 0] += .25
        if step == 2:
            args[0][-1, 1, 2] -= .375
        expected = numpy_ref(REFERENCE, TETS, *args)
        with patch('neuron_sim.fem.material.fem_tangent_action.reference.fem_tangent_action',
                   side_effect=AssertionError), \
                patch.object(kernel.nki, 'simulate', wraps=kernel.nki.simulate) as launches:
            actual = program.run(*args)
        assert launches.call_count == (count + 128 * group - 1) // (128 * group)
        assert actual._fields == FIELDS
        for name, value in zip(FIELDS, actual, strict=True):
            check_field(name, value, expected, TETS, *args[-2:])
            if count > 1:
                np.testing.assert_array_equal(value[[0, 3, 4]], 0)
        assert actual.nodal_force[-1, 2, 1] != 0
        if previous is not None:
            assert not np.array_equal(previous, actual.action[-1])
        previous = actual.action[-1]


@pytest.mark.simulator
def test_unit_stretch():
    from neuron_sim.fem.material.fem_tangent_action import kernel

    position = REFERENCE[None, :4]
    direction = np.zeros_like(position)
    direction[0, 1, 0] = 1
    result = kernel.fem_tangent_action(REFERENCE[:4], TETS[:1], position, direction,
                                       np.array([6], np.float32), np.array([3], np.float32))
    for value in result[:2]:
        np.testing.assert_array_equal(value[0, 0], np.diag([1, 0, 0]))
    for value in result[2:4]:
        np.testing.assert_array_equal(value[0, 0], np.diag([12, 6, 6]))
    forces = [[2, 1, 1], [-2, 0, 0], [0, -1, 0], [0, 0, -1]]
    np.testing.assert_array_equal(result.element_force[0, 0], forces)
    for value in result[5:]:
        np.testing.assert_array_equal(value[0], forces)


@pytest.mark.simulator
@pytest.mark.parametrize('fixed', [False, True, np.arange(len(REFERENCE)) % 2 == 0])
def test_node_masks_and_material_rebinding(fixed):
    from neuron_sim.fem.material.fem_tangent_action import kernel

    program = kernel.build(REFERENCE, TETS)
    position, direction, lam, mu, _, _ = frame(1)
    direction = np.nan_to_num(direction)
    mask = np.broadcast_to(np.asarray(fixed)[..., None], position.shape)
    for valid in (True, np.array([True, False, True])):
        if valid is not True:
            lam[1], mu[1] = np.nan, np.inf
            mu[0] *= 2
        args = position, direction, lam, mu, valid, fixed
        expected = numpy_ref(REFERENCE, TETS, *args)
        for name, value in zip(FIELDS, program.run(*args), strict=True):
            check_field(name, value, expected, TETS, np.broadcast_to(valid, (1, 3)), mask)


@pytest.mark.simulator
@pytest.mark.parametrize('index', range(6))
def test_port_dtype(index):
    from neuron_sim.fem.material.fem_tangent_action import kernel

    args = list(frame(1))
    args[index] = args[index].astype(np.float64 if index < 4 else np.int32)
    with pytest.raises(TypeError):
        kernel.fem_tangent_action(REFERENCE, TETS, *args)


@pytest.mark.simulator
def test_invalid_reference_even_if_disabled():
    from neuron_sim.fem.material.fem_tangent_action import kernel

    tets = TETS.copy()
    tets[1, 0] = tets[1, 1]
    with pytest.raises(ValueError, match='volume'):
        kernel.fem_tangent_action(REFERENCE, tets, *frame(1)[:4], valid=False)


@pytest.fixture(scope='module', params=[1, 7, 129])
def compiled(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.material.fem_tangent_action import kernel
    from neuron_sim.runtime.conv import CAPACITY

    count = request.param
    program = kernel.build(REFERENCE, TETS)
    compiler = compiled_support.namespace()
    args = frame(count)
    data = program.inputs(*args)
    expected = numpy_ref(REFERENCE, TETS, *args)
    batches = []
    for batch, ports in enumerate(program.batches(data)):
        folder = tmp_path_factory.mktemp('tangent')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](program.function, *ports, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert 0 < program.sbuf_peak <= CAPACITY
        indices = np.arange(batch * 128, (batch + 1) * 128)
        indices[indices >= count] = 0
        batches.append((indices, dict(zip(FIELDS, outputs, strict=True))))
    assert len(batches) == (count + 127) // 128
    return batches, expected, data


@pytest.mark.compiled
@pytest.mark.parametrize('name', FIELDS)
def test_compiled_field(compiled, name):
    batches, expected, data = compiled
    for indices, outputs in batches:
        reference = type(expected)(*(value[indices] for value in expected))
        target = getattr(reference, name)
        tile = outputs[name]
        assert tile.shape == (128, 1, target.shape[1], np.prod(target.shape[2:]))
        actual = tile.reshape(target.shape)
        check_field(name, actual, reference, TETS, data.valid[indices], data.fixed[indices])
        if data.nenv > 1:
            np.testing.assert_array_equal(actual[np.isin(indices, [0, 3, 4])], 0)
        if data.nenv == 129 and indices[0] == 0 and name == 'action':
            assert not np.array_equal(actual[6], actual[7])
            assert not np.array_equal(actual[6], actual[8])
