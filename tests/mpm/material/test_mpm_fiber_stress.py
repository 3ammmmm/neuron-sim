"""Tension-only fiber checks of the reference and of the kernel.

The kernel cases run the same dynamic particle batches through NKI and compiled trn2 simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_fiber_stress.reference import mpm_fiber_stress
from neuron_sim.mpm.material.mpm_fiber_stress.reference import mpm_fiber_stress as reference
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.mark.parametrize('scale,threshold,tension', [
    pytest.param(1, 1, 0, id='rotation'),
    pytest.param(0.75, 1, 0, id='compression'),
    pytest.param(1.25, 1.5, 0, id='slack'),
    pytest.param(1.25, 1.25, 0, id='threshold'),
    pytest.param(1.5, 1.25, 2, id='pull'),
    pytest.param(1, 0.75, 2, id='pretension'),
])
def test_rotated_axis(dtype, scale, threshold, tension):
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    nodes = np.array([[[0, 1]]])
    gradients = np.array([[[[0, 1, 0], [0, -1, 0]]]], dtype=dtype)
    velocity = np.array([[[0, scale - 1, 0], [0, 0, 0]]], dtype=dtype)
    slots = nodes >= 0
    _, deformation, _, valid, _ = mpm_deformation_update(
        velocity, nodes, gradients, rotation[None, None], 1, slots.any(-1), slots)
    result = mpm_fiber_stress(deformation, 0.5, 0, 0, [[-3, 0, 0]], threshold, 8,
                              nodes, gradients, valid, slots, 2)
    for field in result[:-1]:
        assert field.dtype == dtype
    np.testing.assert_array_equal(result.valid, [[True]], strict=True)
    np.testing.assert_array_equal(result.current_direction, [[[[0, -1, 0]]]])
    np.testing.assert_array_equal(result.stretch, [[[scale]]])
    np.testing.assert_array_equal(result.fiber_energy, [[[tension**2 / 32]]])
    piola = np.zeros((1, 1, 3, 3))
    piola[0, 0, 1, 0] = tension
    np.testing.assert_array_equal(result.fiber_piola, piola)
    np.testing.assert_array_equal(result.first_piola, piola)
    np.testing.assert_array_equal(result.kirchhoff, np.diag([0, tension * scale, 0])[None, None])
    load = -0.5 * tension * scale
    expected = np.array([[[0, load, 0], [0, -load, 0]]])
    np.testing.assert_array_equal(result.slot_force, expected[:, None])
    np.testing.assert_array_equal(result.grid_force, expected)


def check(actual, expected):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    rng = np.random.default_rng(27)
    deformation = (np.eye(3) + rng.uniform(-0.2, 0.2, (nenv, 2, 3, 3))).astype(dtype)
    directions = np.array([[[2, 1, 0], [0, 1, -3]], [[-1, 2, 1], [1, 1, 2]]], dtype=dtype)
    thresholds = np.array([[0.75, 0.875], [1.125, 0.625]], dtype=dtype)
    stiffness = np.array([[2, 3], [1, 2.5]], dtype=dtype)
    volumes = np.array([0.25, 0.5], dtype=dtype)
    nodes = np.broadcast_to([[0, 1, 1, 2], [2, 1, 3, 0]], (nenv, 2, 4))
    gradients = np.broadcast_to(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], dtype=dtype),
                                (*nodes.shape, 3))
    result = mpm_fiber_stress(deformation, volumes, 1.5, 0.75, directions, thresholds, stiffness,
                              nodes, gradients, deformation[..., 0, 0] > 0, nodes >= 0, 5)
    np.testing.assert_array_equal(result.valid, np.ones((nenv, 2), bool), strict=True)
    current = np.empty((nenv, 2, 2, 3))
    stretch = np.empty((nenv, 2, 2))
    energy = np.empty_like(stretch)
    fiber = np.zeros(deformation.shape)
    total = np.empty_like(fiber)
    tau = np.empty_like(fiber)
    forces = np.empty(gradients.shape)
    grid = np.zeros((nenv, 5, 3))
    for env, particle in np.ndindex(nenv, 2):
        matrix = deformation[env, particle].astype(float)
        metric = matrix.T @ matrix
        strain = (metric - np.eye(3)) / 2
        volume = float(volumes[particle])
        for family, axis in enumerate(directions[particle].astype(float)):
            index = env, particle, family
            squared = axis @ metric @ axis
            length = np.sqrt(squared / (axis @ axis))
            current[index] = matrix @ axis / np.sqrt(squared)
            stretch[index] = length
            extension = max(0, length - thresholds[particle, family])
            tension = stiffness[particle, family] * extension
            energy[index] = volume * tension * extension / 2
            second = tension / length * np.outer(axis, axis) / (axis @ axis)
            fiber[env, particle] += matrix @ second
        base = 1.5 * (np.trace(strain) * matrix + matrix @ strain)
        total[env, particle] = base + fiber[env, particle]
        tau[env, particle] = total[env, particle] @ matrix.T
        for slot, node in enumerate(nodes[env, particle]):
            reference_grad = matrix.T @ gradients[env, particle, slot]
            load = -volume * total[env, particle] @ reference_grad
            forces[env, particle, slot] = load
            grid[env, node] += load
    ratios = []
    for actual, expected in zip(result[:-1], (current, stretch, energy, fiber, total, tau, forces, grid), strict=True):
        assert actual.dtype == dtype
        ratios.append(check(actual, expected))
    ratios.append(check(result.grid_force.sum(axis=1), np.zeros((nenv, 3))))
    np.testing.assert_array_equal(result.grid_force[:, 4], 0)
    np.testing.assert_array_equal(result.fiber_energy[energy == 0], 0)


def test_energy_directional_derivative():
    matrix = np.array([[1.25, 0.25, 0], [-0.125, 1.125, 0.25], [0.125, 0, 1]])
    axes = np.array([[1, 2, 0], [1, 0, -1]])
    gradients = np.array([[[[0.25, 1, -0.5], [-0.25, -1, 0.5]]]])
    result = mpm_fiber_stress(matrix[None, None], 0.5, 2, 1, axes, [1, 0.75], [3, 2],
                              np.array([[[0, 1]]]), gradients, np.ones((1, 1), bool), np.ones((1, 1, 2), bool), 2)

    def energy(trial):
        strain = (trial.T @ trial - np.eye(3)) / 2
        base = strain.trace()**2 + np.sum(strain**2)
        first = np.linalg.norm(trial[:, 0] + 2 * trial[:, 1]) / np.sqrt(5)
        second = np.linalg.norm(trial[:, 0] - trial[:, 2]) / np.sqrt(2)
        fibers = 1.5 * max(first - 1, 0)**2 + max(second - 0.75, 0)**2
        return 0.5 * np.array([fibers, fibers + base])

    check(result.fiber_energy.sum(), energy(matrix)[0])
    step = np.cbrt(np.finfo(float).eps)
    for displacement in np.eye(3):
        variation = np.outer(displacement, gradients[0, 0, 0]) @ matrix
        derivative = (energy(matrix + step * variation) - energy(matrix - step * variation)) / (2 * step)
        work = [0.5 * np.sum(result.fiber_piola * variation), -result.grid_force[0, 0] @ displacement]
        np.testing.assert_allclose(work, derivative, rtol=0, atol=8 * step**2)


def test_disabled_and_invalid(dtype):
    deformation = np.broadcast_to(np.eye(3, dtype=dtype), (1, 5, 3, 3)).copy()
    deformation[0, :, 0, 0] = [1.5, 1.25, np.nan, -1, 0]
    valid = np.array([[True, True, False, True, True]])
    nodes = np.full((1, 5, 3), -9)
    nodes[0, 0, 0] = 0
    slots = np.ones_like(nodes, bool)
    slots[0, 1] = False
    slots[0, 0, 2] = False
    gradients = np.ones((*nodes.shape, 3), dtype=dtype)
    gradients[0, 0, 1] = 0
    gradients[~slots] = np.nan
    directions = np.full((5, 1, 3), np.nan, dtype=dtype)
    directions[:2] = [1, 0, 0]
    grid_args = nodes, gradients, valid, slots, 1
    with np.errstate(all='raise'):
        result = mpm_fiber_stress(deformation, 1, 1, 2, directions, 1, 0, *grid_args)
    np.testing.assert_array_equal(result.valid, [[True, True, False, False, False]])
    np.testing.assert_array_equal(result.stretch, [[[1.5], [1.25], [0], [0], [0]]])
    np.testing.assert_array_equal(result.current_direction[0, 2:], 0)
    np.testing.assert_array_equal(result.fiber_piola, 0)
    np.testing.assert_array_equal(result.fiber_energy, 0)
    base = mpm_stress_scatter(deformation, 1, 1, 2, *grid_args)
    for actual, expected in zip(result[-5:], base, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    with np.errstate(all='raise'):
        reinforced = mpm_fiber_stress(deformation, 1, 1, 2, directions, 1, 4, *grid_args)
    np.testing.assert_array_equal(reinforced.fiber_energy, [[[0.5], [0.125], [0], [0], [0]]])
    np.testing.assert_array_equal(reinforced.slot_force[0, 1:], 0)
    np.testing.assert_array_equal(reinforced.slot_force[0, 0, 1:], 0)
    np.testing.assert_array_equal(reinforced.grid_force, base[3] - [[[3, 0, 0]]])


@pytest.mark.parametrize('axis,threshold,stiffness', [([0, 0, 0], 1, 1), ([1, 0, 0], 0, 1), ([1, 0, 0], 1, -1)])
def test_invalid_fiber(axis, threshold, stiffness):
    nodes = np.empty((1, 1, 0), int)
    with pytest.raises(ValueError, match='expected finite'):
        mpm_fiber_stress(np.eye(3)[None, None], 1, 1, 1, [axis], threshold, stiffness, nodes,
                         np.empty((*nodes.shape, 3)), np.ones((1, 1), bool), nodes >= 0, 0)


BOUND = 16 * np.finfo(np.float32).eps


def particles(case, count, families):
    rng = np.random.default_rng(127)
    shape = (count, 3)
    axes = np.array([[2, 0, 0], [1, -2, .5]], np.float32)[:families]
    gradient = np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy()
    gradient[..., 0, 0] = rng.uniform(1.15, 1.45, shape)
    gradient[..., 1, 1] = rng.uniform(.75, .9, shape)
    gradient[..., 0, 1] = rng.uniform(-.2, .2, shape)
    if case in ('rotation', 'compression'):
        gradient[:] = [[0, -1, 0], [1.5 if case == 'rotation' else .75, 0, 0], [0, 0, 1]]
    if case in ('tail', 'families'):
        gradient += rng.uniform(-.04, .04, gradient.shape).astype(np.float32)
    data = SimpleNamespace(
        nenv=count, deformation_gradient=gradient,
        reference_volume=rng.uniform(.1, .6, shape).astype(np.float32),
        lame_lambda=rng.uniform(.2, .7, shape).astype(np.float32),
        shear_modulus=rng.uniform(.3, .9, shape).astype(np.float32),
        reference_direction=np.broadcast_to(axes, (*shape, families, 3)).copy(),
        stretch_threshold=np.broadcast_to(np.array([1., .65], np.float32)[:families], (*shape, families)).copy(),
        stiffness=rng.uniform(.5, 2., (*shape, families)).astype(np.float32),
        node_index=rng.integers(0, 4, (*shape, 3), dtype=np.int32),
        weight_gradient=rng.uniform(-1, 1, (*shape, 3, 3)).astype(np.float32),
        particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool))
    if case == 'families':
        data.reference_direction[:, 1, 0] = [.5, .25, -.5]
        data.stiffness[:, 2, 0] = 0
    if case == 'shared':
        data.node_index[:] = [[1, 1, 2], [1, 3, 1], [2, 2, 1]]
        data.node_index[1::2] = (data.node_index[1::2] + 1) % 4
        data.neighbor_valid[:, 2] = False
        data.weight_gradient[:, 2] = np.nan
        data.node_index[:, 2] = -1
        data.weight_gradient[:, 1, 1] = 0
        data.node_index[:, 1, 1] = 90
    if case == 'invalid':
        gradient[:, 0, 0, 0] = np.resize([0, -1, np.nan, np.inf], count)
        data.particle_valid[:, 1] = False
        data.reference_direction[:, :2] = np.nan
        data.reference_volume[:, :2] = np.nan
        data.stiffness[:, :2] = np.nan
        data.weight_gradient[:, :2] = np.nan
        data.node_index[:, :2] = -7
    return data


def launch(level, leaf, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    batches = []
    for index, inputs in enumerate(leaf.batches(data)):
        if level == 'nki':
            outputs = leaf.simulate_batch(*inputs)
        else:
            directory = folder / str(index)
            directory.mkdir(parents=True)
            from tests.support import compiled
            compile_trn2 = compiled.namespace()['compile_trn2']
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(leaf.function, *inputs, artifacts_dir=str(directory),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (directory / 'log-neuron-cc.txt').read_text()
            report = resources(directory)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] <= leaf.instructions['DMA']
        assert tuple(field.dtype for field in outputs) == (np.float32,) * 8 + (np.int32,)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return [np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)]


def compare(data, outputs):
    from neuron_sim.mpm.material.mpm_fiber_stress import kernel as mpm_fiber_stress

    expected = reference(*(getattr(data, name) for name in mpm_fiber_stress.BINDING.reads), nnode=4)
    actual = type(expected)(*(value.reshape(goal.shape) for value, goal in zip(outputs, expected, strict=True)))
    assert_array_equal(actual.valid, expected.valid)
    threshold = data.stretch_threshold
    near = expected.valid[..., None] & (abs(expected.stretch - threshold) < BOUND * (abs(threshold) + 1))
    assert near.sum() <= .01 * near.size
    assert_array_equal(actual.fiber_energy[~near] > 0, expected.fiber_energy[~near] > 0)
    assert np.all(actual.fiber_energy >= 0)
    assert_array_equal(actual.fiber_energy[expected.fiber_energy == 0], 0)
    inactive = ~np.any(expected.fiber_energy > 0, axis=-1)
    assert_array_equal(actual.fiber_piola[inactive], 0)
    off = ~expected.valid[..., None] | ~data.neighbor_valid | ~np.any(data.weight_gradient, axis=-1)
    assert_array_equal(actual.slot_force[off], 0)
    grid_scale = np.zeros_like(expected.grid_force, dtype=np.float64)
    env, particle, slot = np.nonzero(~off)
    np.add.at(grid_scale, (env, data.node_index[env, particle, slot]), abs(expected.slot_force[~off]))
    assert_array_equal(actual.grid_force[grid_scale == 0], 0)
    for name in expected._fields[:-1]:
        value = getattr(actual, name)
        goal = getattr(expected, name).astype(np.float64)
        if name != 'grid_force':
            assert_array_equal(value[~expected.valid], 0)
        error = abs(value - goal)
        ratio = error / (BOUND * (1 + (grid_scale if name == 'grid_force' else abs(goal))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], goal[worst])
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count', 'families'), [
    ('rotation', 1, 1), ('compression', 7, 1), ('families', 7, 2), ('shared', 7, 2),
    ('invalid', 7, 2), ('runtime', 7, 2), ('tail', 129, 2)])
def test_fiber(level, case, count, families, tmp_path):
    from neuron_sim.mpm.material.mpm_fiber_stress import kernel as mpm_fiber_stress

    data = particles(case, count, families)
    leaf = mpm_fiber_stress.build(nparticle=3, nfamily=families, nslot=3, nnode=4)
    result = compare(data, launch(level, leaf, data, tmp_path / 'initial'))
    if case in ('rotation', 'compression'):
        assert_array_equal(result.current_direction[..., 1], 1.)
        assert_array_equal(result.stretch, 1.5 if case == 'rotation' else .75)
        assert_array_equal(result.fiber_energy > 0, case == 'rotation')
    if case == 'runtime':
        data.deformation_gradient[:, 1] = [[0, -1, 0], [.7, 0, 0], [0, 0, 1]]
        changed = compare(data, launch(level, leaf, data, tmp_path / 'changed'))
        assert_array_equal(changed.fiber_energy[:, 1, 0], 0)
        assert_array_equal(changed.first_piola[:, [0, 2]], result.first_piola[:, [0, 2]])
        assert np.all(np.any(changed.grid_force != result.grid_force, axis=(1, 2)))
