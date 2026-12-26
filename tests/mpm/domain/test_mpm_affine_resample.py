"""Independent hat-function quadrature and analytic APIC split/merge checks.

The kernel cases compare both device execution paths with the reference, including rejected records.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_affine_resample.reference import mpm_affine_resample
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles

SHAPE = (4, 3, 5)
ORIGIN = np.array([-1, -0.5, 1])
SPACING = np.array([1, 0.5, 0.75])
NODES = ORIGIN + np.array(list(np.ndindex(SHAPE))) * SPACING


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    peak = 0.0

    def compare(actual, expected):
        nonlocal peak
        assert actual.dtype == dtype
        expected = np.asarray(expected, dtype=float)
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max(initial=0))

    yield compare


def reference_scene(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], nenv, axis=0)

    phase = batch([3, 3, 8, -1, -1], np.int32)
    position = batch([[0.5, 0.25, 2.125], [-0.25, -0.25, 1.375], [0.25, 0.125, 2.25], [np.nan]*3, [np.nan]*3])
    velocity = batch([[0.5, -1, 0.25], [1, 0.25, -0.5], [0, 0.25, 0.75], [np.nan]*3, [np.nan]*3])
    mass = batch([3, 1, 2, 0, 0])
    history = batch(np.arange(30).reshape(5, 2, 3) / 8)
    gradient = batch(np.arange(45).reshape(5, 3, 3) / 16)
    return Particles(position, velocity, mass, batch([1, 2, 4, 0, 0]), phase, phase >= 0,
                     gradient, gradient - dtype(0.5), history)


def run(state, sources, targets, weights=None, offsets=None):
    def batch(values, kind=np.int32):
        return np.repeat(np.asarray(values, dtype=kind)[None], len(state.material), axis=0)

    dtype = state.particle_mass.dtype
    if weights is None:
        weights = np.ones(np.shape(targets))
    if offsets is None:
        offsets = np.zeros((*np.shape(targets), 3))
    return mpm_affine_resample(state, batch(sources), batch(targets), batch(weights, dtype), batch(offsets, dtype),
                               SHAPE, ORIGIN, SPACING)


def scatter(state, env, slots):
    mass = np.zeros(len(NODES))
    momentum = np.zeros_like(NODES)
    for slot in slots:
        delta = NODES - state.particle_position[env, slot]
        weight = np.maximum(0, 1 - abs(delta) / SPACING).prod(axis=1)
        amount = state.particle_mass[env, slot] * weight
        mass += amount
        momentum += amount[:, None] * (state.particle_velocity[env, slot] + delta @ state.affine[env, slot].T)
    return mass, momentum


def check_grid(check, result, env=0):
    particles = result.particles
    mass, momentum = scatter(particles, env, np.flatnonzero(particles.particle_valid[env]))
    check(result.grid_mass[env], mass)
    check(result.grid_momentum[env], momentum)


@pytest.mark.parametrize('field', [np.zeros((3, 3)), [[0, -2, 1], [2, 0, -3], [-1, 3, 0]],
                                   [[0, 1, -2], [0, 0, 0.5], [0, 0, 0]]], ids=['translation', 'rotation', 'shear'])
def test_split_merge(dtype, check, field):
    state = reference_scene(dtype)
    state.affine[0, 0] = field
    split = run(state, [[0, -1]], [[4, 0, 99]], [[1, 3, 0]], [[[0.5, 0, 0], [0, 0, 0], [np.nan]*3]])
    assert not split.unhandled.any()
    new = split.particles
    delta = np.array([[0.375, 0, 0], [-0.125, 0, 0]])
    check(new.particle_position[0, [4, 0]], state.particle_position[0, 0] + delta)
    check(new.particle_velocity[0, [4, 0]], state.particle_velocity[0, 0] + delta @ np.asarray(field).T)
    check(new.particle_mass[0, [4, 0]], [0.75, 2.25])
    check(new.volume[0, [4, 0]], [0.25, 0.75])
    check(new.affine[0, [4, 0]], field)
    check(new.history[0, [4, 0]], state.history[0, 0])
    check(new.deformation_gradient[0, [4, 0]], state.deformation_gradient[0, 0])
    np.testing.assert_array_equal(new.material[0, [4, 0]], 3)
    check(split.source_moment[0, 0], 3 * np.diag(SPACING**2 / 4))
    check(split.target_moment, split.source_moment)
    check_grid(check, split)
    merged = run(new, [[0, 4]], [[0]])
    assert not merged.unhandled.any()
    for original, actual in zip(state, merged.particles, strict=True):
        np.testing.assert_array_equal(actual[0, 4], 0)
        if original.dtype.kind == 'f':
            check(actual[0, :3], original[0, :3])
        else:
            np.testing.assert_array_equal(actual[0, :3], original[0, :3])
    check_grid(check, merged)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moments_and_materials(dtype, check, nenv):
    state = reference_scene(dtype, nenv)
    rng = np.random.default_rng(39)
    for field in (state.particle_velocity, state.affine, state.history, state.deformation_gradient):
        field[:] = rng.uniform(-1, 1, field.shape)
    state.particle_mass[:, :2] = rng.uniform(0.75, 1.25, (nenv, 2))
    state.particle_position[:, 1] = [0.25, 0.125, 1.9375]
    state.material[1::2, :2] = 5
    saved = [field.copy() for field in state]
    result = run(state, [[1, 0], [2, -1]], [[3, -1], [2, 4]], [[1, 0], [1, 1]],
                 [[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0.25, 0, 0]]])
    assert not result.unhandled.any()
    new = result.particles
    for actual, original, output in zip(state, saved, new, strict=True):
        np.testing.assert_array_equal(actual, original)
        assert not np.shares_memory(actual, output)
        np.testing.assert_array_equal(output[:, :2], 0)
    np.testing.assert_array_equal(new.material[:, 3], state.material[:, 0])
    np.testing.assert_array_equal(new.material[:, [2, 4]], 8)
    np.testing.assert_array_equal(new.particle_valid[:, 2:], True)
    check(new.history[:, [2, 4]], state.history[:, 2:3])
    for env in range(nenv):
        mass, momentum = scatter(state, env, [0, 1])
        total = mass.sum()
        center = mass @ NODES / total
        mean = momentum.sum(axis=0) / total
        radius = NODES - center
        check(result.center[env, 0], center)
        check(result.velocity[env, 0], mean)
        check(new.particle_position[env, 3], center)
        check(new.particle_velocity[env, 3], mean)
        check(new.particle_mass[env, 3], total)
        check(new.volume[env, 3], 3)
        for original, output in ((state.history, new.history), (state.deformation_gradient, new.deformation_gradient)):
            check(output[env, 3], np.average(original[env, :2].astype(float), axis=0,
                                            weights=state.particle_mass[env, :2].astype(float)))
        check(result.source_moment[env, 0], radius.T @ (mass[:, None] * radius))
        diagonal = total * (center - [0, 0, 1.75]) * ([1, 0.5, 2.5] - center)
        check(result.target_moment[env, 0], np.diag(diagonal))
        check(new.affine[env, 3], momentum.T @ radius / diagonal)
        check_grid(check, result, env)
        other_mass, other_momentum = scatter(state, env, [2])
        check(result.grid_mass[env].sum(), total + other_mass.sum())
        check(result.grid_momentum[env].sum(axis=0), (momentum + other_momentum).sum(axis=0))
        spin = np.cross(NODES, momentum + other_momentum).sum(axis=0)
        check(np.cross(NODES, result.grid_momentum[env]).sum(axis=0).astype(dtype), spin)


def test_rank_one_spin(dtype, check):
    state = reference_scene(dtype)
    state.particle_position[0, :2] = [[-0.5, -0.25, 1], [0.5, -0.25, 1]]
    state.particle_mass[0, :2] = 1
    state.particle_velocity[0, :2] = [[0, -1, -2], [0, 1, 2]]
    state.affine[0, :2] = 0
    result = run(state, [[0, 1]], [[1]])
    assert not result.unhandled.any()
    check(result.target_moment[0, 0], np.diag([0, 0.125, 0]))
    check(result.particles.affine[0, 1], [[0, -8, 0], [0, 0, 0], [0, 0, 0]])
    _, momentum = scatter(result.particles, 0, [1])
    np.testing.assert_array_equal(np.cross(NODES, momentum).sum(axis=0), [0, 0, 1])
    check_grid(check, result)


def test_node_collapse(dtype, check):
    state = reference_scene(dtype)
    state.particle_position[0, :2] = NODES[-1]
    state = state._replace(history=state.history[..., 0, 0])
    result = run(state, [[0, 1]], [[4]])
    assert not result.unhandled.any()
    check(result.particles.affine[0, 4], 0)
    check(result.source_moment, 0)
    check(result.target_moment, 0)
    check(result.particles.history[0, 4], 0.1875)
    check(result.grid_momentum[0, -1], [2.5, -2.75, 0.25])
    check_grid(check, result)


@pytest.mark.parametrize(('sources', 'targets'), [([[0, 2]], [[0]]), ([[3]], [[4]]), ([[0]], [[2]]),
    ([[0]], [[0, -1]]), ([[0]], [[5]]), ([[0, 0]], [[4]]), ([[0]], [[3, 3]]), ([[0], [1]], [[4], [4]]),
    ([[0], [0]], [[3], [4]]), ([[0, 5]], [[3]]), ([[-1]], [[3]])])
def test_atomic_rejection(dtype, check, sources, targets):
    state = reference_scene(dtype)
    result = run(state, sources, targets)
    assert result.unhandled.all()
    for output, original in zip(result.particles, state, strict=True):
        np.testing.assert_array_equal(output, original)
    for diagnostic in result[2:6]:
        np.testing.assert_array_equal(diagnostic, 0)
    check_grid(check, result)


def test_isolated_failure(dtype, check):
    state = reference_scene(dtype, 129)
    state.material[::2, 1] = 8
    result = run(state, [[0, 1], [2, -1]], [[0], [3]])
    np.testing.assert_array_equal(result.unhandled[:, 0], np.arange(129) % 2 == 0)
    assert not result.unhandled[:, 1].any()
    for actual, original in zip(result.particles, state, strict=True):
        np.testing.assert_array_equal(actual[::2, :2], original[::2, :2])
        np.testing.assert_array_equal(actual[1::2, 1], 0)
        np.testing.assert_array_equal(actual[:, 2], 0)
    check(result.particles.history[:, 3], state.history[:, 2])
    check(result.particles.particle_mass[1::2, 0], 4)
    check_grid(check, result, 127)
    check_grid(check, result, 128)


def test_oblique_full_capacity(dtype, check):
    state = reference_scene(dtype)
    state = Particles(*(field[:, :3] for field in state))
    state.particle_position[0, 1] = [0.25, 0.125, 1.9375]
    result = run(state, [[0, 1]], [[1, 0]], [[1, 3]], [[[0.25, -0.125, 0.25], [0, 0, 0]]])
    assert not result.unhandled.any()
    new = result.particles
    center = np.array([0.4375, 0.21875, 2.078125])
    shift = np.array([0.25, -0.125, 0.25])
    points = np.array([center - shift / 4, center + 3 * shift / 4])
    check(new.particle_position[0, :2], points)
    check(new.particle_mass[0, :2], [3, 1])
    check(new.volume[0, :2], [2.25, 0.75])
    check(new.history[0, :2], (3 * state.history[0, 0] + state.history[0, 1]) / 4)
    before, incoming = scatter(state, 0, [0, 1])
    after, outgoing = scatter(new, 0, [0, 1])
    radius = NODES - center
    moment = radius.T @ (after[:, None] * radius)
    assert moment[0, 1] != 0
    check(result.target_moment[0, 0], moment)
    check(result.source_moment[0, 0], radius.T @ (before[:, None] * radius))
    slope = np.linalg.solve(moment, radius.T @ incoming).T
    check(new.affine[0, :2], slope)
    check(new.particle_velocity[0, :2], incoming.sum(axis=0) / 4 + (points - center) @ slope.T)
    check((outgoing.T @ radius).astype(dtype), incoming.T @ radius)
    check_grid(check, result)


def test_no_capacity(dtype, check):
    state = Particles(*(field[:, :0] for field in reference_scene(dtype)))
    result = run(state, [[0]], [[0]])
    assert result.unhandled.all()
    check(result.grid_mass, 0)
    check(result.grid_momentum, 0)


def test_empty_batch(dtype):
    result = run(reference_scene(dtype, 0), [[0]], [[0]])
    assert result.grid_momentum.shape == (0, 60, 3)
    assert result.unhandled.shape == (0, 1)


def test_bad_split_does_not_claim_slot(dtype, check):
    state = reference_scene(dtype)
    result = run(state, [[0], [2]], [[0, 4], [2, 4]], offsets=[[[0, 0, 0], [5, 0, 0]],
                                                              [[0, 0, 0], [0, 0, 0.25]]])
    np.testing.assert_array_equal(result.unhandled, [[True, False]])
    check(result.particles.particle_mass[0], [3, 1, 1, 0, 1])
    check(result.particles.history[0, [2, 4]], state.history[0, 2])
    check_grid(check, result)


GRID = (3, 2, 2)
CASES = [('rotation', 1), ('shear', 7), ('merge', 7), ('conflict', 7), ('material', 7),
         ('rank_one', 1), ('collapse', 1), ('oblique', 129), ('invalid', 7)]


def kernel_scene(case, nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype=dtype)[None], nenv, axis=0)

    position = batch([[.5, .5, .5], [1.5, .25, .75], [1.25, .75, .25], [np.nan] * 3, [np.nan] * 3])
    velocity = batch([[.25, -.5, .125], [-.5, .75, .25], [.25, .25, -.5], [np.nan] * 3, [np.nan] * 3])
    mass, volume = batch([3, 1, 2, 0, 0]), batch([1, 2, 4, 0, 0])
    material = batch([3, 3, 8, -1, -1], np.int32)
    valid = material >= 0
    gradient = batch(np.arange(45).reshape(5, 3, 3) / 16)
    affine = batch([[[0, -1, 0], [1, 0, 0], [0, 0, 0]]] * 5)
    history = batch(np.arange(20).reshape(5, 2, 2) / 8)
    history[:, :, 0, 0] += np.arange(nenv, dtype=np.float32)[:, None]
    source = batch([[0, -1], [2, -1]], np.int32)
    target = batch([[0, 3], [4, -1]], np.int32)
    weight = batch([[1, 1], [1, 0]])
    offset = batch([[[-.25, 0, 0], [.25, 0, 0]], [[0, 0, 0], [np.nan] * 3]])
    if case == 'shear':
        affine[:, 0] = [[0, .75, -.5], [0, 0, .25], [0, 0, 0]]
        weight[:, 0] = [1, 3]
        offset[:, 0, 1] = [0, .25, .125]
    elif case == 'merge':
        source[:, 0] = [1, 0]
        target[:, 0] = [3, -1]
        weight[:, 0] = [1, 0]
        material[:, :2] = 2**25 + 1
    elif case == 'material':
        source[:, 0] = [0, 1]
        material[:, 0] = 2**25
        material[:, 1] = 2**25 + 1
    elif case == 'conflict':
        target[0, 1, 0] = 3
        source[1, 1, 0] = 0
        source[2, 0, 1] = 0
        target[3, 0, 1] = 0
        target[4, 0, 1] = 1
        target[5:, 1, 0] = 3
        offset[5:, 0, 1] = [4, 0, 0]
    elif case in ('rank_one', 'collapse'):
        position[:, :2] = [[.5, .5, 0], [1.5, .5, 0]] if case == 'rank_one' else [2, 1, 1]
        mass[:, :2] = 1
        source[:, 0] = [0, 1]
        weight[:, 0] = [1, 0]
    elif case == 'oblique':
        rng = np.random.default_rng(139)
        for field in (affine, gradient, velocity, history):
            field[:] = rng.uniform(-1, 1, field.shape)
        source[::2, 0] = [1, 0]
        source[1::4, 0] = [1, -1]
        target[1::4, 0, 0] = 1
        offset[:, 0, 1] = rng.uniform(-.2, .2, (nenv, 3))
        weight[:, 0] = rng.uniform(.5, 1.5, (nenv, 2))
        target[-1, 0] = [3, 1]
        material[-1, :2] = 71
    elif case == 'invalid':
        source[0, 0, 0] = -2
        target[1, 0, 0] = 5
        weight[2, 0, 0] = -1
        weight[3, 0, 0] = np.inf
        offset[4, 0, 0] = np.nan
        volume[5, 0] = 0
        source[6, 0, 0] = 4
    state = Particles(position, velocity, mass, volume, material, valid, gradient, affine, history)
    requests = (source, target, weight, offset)
    return state, *requests, GRID


def compiled(program, data, tmp_path):
    from tests.support import compiled as compiled_support

    tools = compiled_support.namespace()
    batches = []
    for number, args in enumerate(program.batches(data)):
        folder = tmp_path / str(number)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    return [np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
            for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True)]


def compare(actual, expected):
    from neuron_sim.mpm.domain.mpm_affine_resample import kernel as device

    peak = 0.
    for name, result, reference in zip(device.BINDING.writes, actual, expected, strict=True):
        assert result.shape == reference.shape
        if reference.dtype.kind != 'f':
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        assert result.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite], err_msg=name)
        value = reference[finite].astype(np.float64)
        ratio = abs(result[finite] - value) / (16 * np.finfo(np.float32).eps * (1 + abs(value)))
        error = ratio.max(initial=0.)
        assert error <= 1., (name, error)
        peak = max(peak, error)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_resample(case, nenv, level, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_affine_resample import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    inputs = kernel_scene(case, nenv)
    expected = mpm_affine_resample(*inputs)
    saved = [field.copy() for field in inputs[0]]
    if level == 'nki':
        with simulator_only():
            result = device.run(*inputs)
        actual = (*result.particles, *result[1:])
    else:
        spec, data = device.prepare(*inputs)
        program = device.build(spec)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        actual = compiled(program, data, tmp_path)
    compare(actual, (*expected.particles, *expected[1:]))
    for original, current in zip(saved, inputs[0], strict=True):
        np.testing.assert_array_equal(current, original)
    if case in ('invalid', 'material', 'conflict'):
        for field, original in zip(actual[:9], saved, strict=True):
            np.testing.assert_array_equal(field[:, :2], original[:, :2])
