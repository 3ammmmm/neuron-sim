"""Closed-form paths and independent scalar J2 and nodal force checks.

The kernel cases run identical material paths through NKI and compiled trn2 programs.
"""

import math
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.material.mpm_deviatoric_plasticity.reference import mpm_deviatoric_plasticity


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_inputs(dtype, count=1, particles=1):
    shape = (count, particles)
    strain = np.zeros((*shape, 3, 3), dtype=dtype)
    nodes = np.broadcast_to([0, 1, 0, 2], (*shape, 4)).copy()
    gradients = np.array([[1, 2, -1], [-2, 0, 1], [1, -1, 2], [0, -1, -2]], dtype=dtype)
    return dict(strain=strain, plastic_strain=strain.copy(), equivalent_plastic_strain=np.zeros(shape, dtype),
                volume=np.ones(shape, dtype), shear_modulus=128, yield_stress=2, hardening_modulus=128,
                node_index=nodes, weight_gradient=np.broadcast_to(gradients, (*nodes.shape, 3)).copy(),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones_like(nodes, bool), nnode=4)


def scalar_return(strain, old, alpha, shear, initial, hardening):
    mean = sum(float(strain[axis, axis]) for axis in range(3)) / 3
    trial = np.empty((3, 3))
    for row, col in np.ndindex(3, 3):
        elastic = float(strain[row, col]) - float(old[row, col]) - (mean if row == col else 0)
        trial[row, col] = 2 * shear * elastic
    mises = math.sqrt(1.5 * sum(component**2 for component in trial.flat))
    strength = initial + hardening * alpha
    if mises <= strength:
        return trial, mises, 0, old, alpha, trial
    radius = (3 * shear * strength + hardening * mises) / (3 * shear + hardening)
    returned = trial * radius / mises
    change = (trial - returned) / (2 * shear)
    increment = math.sqrt(2 * np.sum(change**2) / 3)
    return trial, mises, increment, old + change, alpha + increment, returned


def reference(data):
    shape = data['particle_valid'].shape
    tensor = np.zeros((*shape, 3, 3))
    scalar = np.zeros(shape)
    fields = (tensor.copy(), scalar.copy(), scalar.copy(), tensor.copy(), scalar.copy(), tensor.copy())
    slots = np.zeros_like(data['weight_gradient'], dtype=float)
    grid = np.zeros((shape[0], data['nnode'], 3))
    magnitude = np.zeros_like(grid)
    for env, particle in np.ndindex(shape):
        key = env, particle
        args = [float(np.broadcast_to(data[name], shape)[key]) for name in
                ('equivalent_plastic_strain', 'shear_modulus', 'yield_stress', 'hardening_modulus')]
        result = scalar_return(data['strain'][key], data['plastic_strain'][key], *args)
        for field, value in zip(fields, result, strict=True):
            field[key] = value
        for slot, node in enumerate(data['node_index'][key]):
            gradient = data['weight_gradient'][key][slot]
            for row in range(3):
                force = -float(data['volume'][key]) * sum(result[-1][row, col] * float(gradient[col])
                                                          for col in range(3))
                slots[key][slot, row] = force
                grid[env, node, row] += force
                magnitude[env, node, row] += abs(force)
    return (*fields, slots, grid), magnitude


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_shared_nodes(dtype, count):
    data = reference_inputs(dtype, count, 4)
    data['strain'][:] = np.array([[[2, 3, 0], [3, -1, 0], [0, 0, -1]],
                                  [[0, 0, 0], [0, -6, 0], [0, 0, 0]],
                                  [[-1, 0, 3], [0, -1, 0], [3, 0, 2]],
                                  [[1, 0, 0], [0, 1, 0], [0, 0, 4]]]) / 256
    data['volume'][:, 0] = (np.arange(count) + 1) / 8
    data['yield_stress'] = [2, 3, 8, 1]
    data['hardening_modulus'] = [128, 0, 128, 128]
    data['equivalent_plastic_strain'][:, 3] = 1 / 64
    data['node_index'][:, 1] = [1, 2, 2, 0]
    expected, _ = reference(data)
    result = mpm_deviatoric_plasticity(**data)
    for actual, target in zip(result[:-1], expected, strict=True):
        assert actual.dtype == dtype
        assert_array_equal(actual, target)
    assert_array_equal(result.valid, data['particle_valid'], strict=True)
    assert_array_equal(result.grid_force.sum(axis=1), 0)


def test_float32_mixed():
    data = reference_inputs(np.float32, 129, 5)
    rng = np.random.default_rng(20)
    strain = rng.uniform(-0.02, 0.02, data['strain'].shape)
    data['strain'][:] = strain + strain.swapaxes(-1, -2)
    data['plastic_strain'][..., 1, 2] = data['plastic_strain'][..., 2, 1] = 0.003
    data['equivalent_plastic_strain'][:] = 0.01
    data['shear_modulus'] = np.array([0, 21.4, 42.7, 72.3, 103.5], np.float32)
    data['volume'][:] = rng.uniform(0.1, 0.8, data['volume'].shape)
    data['weight_gradient'][:] = rng.uniform(-1, 1, data['weight_gradient'].shape)
    expected, magnitude = reference(data)
    result = mpm_deviatoric_plasticity(**data)
    assert_array_equal(result.valid, data['particle_valid'], strict=True)
    ratios = []
    for actual, target in zip(result[:-1], expected, strict=True):
        scale = magnitude if actual is result.grid_force else abs(target)
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratios.append(np.max(abs(actual - target) / bound).item())
        assert ratios[-1] <= 1


def test_unload_reload(dtype):
    data = reference_inputs(dtype)
    direction = np.diag([2, -1, -1]).astype(dtype)
    for axial, trial, returned, alpha in [(6, 6, 3, 2), (3, 0, 0, 2), (5, 2, 2, 2), (6, 3, 3, 2), (10, 7, 4, 4)]:
        data['strain'][0, 0, 0, 0] = axial / 256
        result = mpm_deviatoric_plasticity(**data)
        assert_array_equal(result.trial_equivalent, trial)
        assert_array_equal(result.stress[0, 0], direction * returned / 3)
        assert_array_equal(result.equivalent_plastic_strain, alpha / 256)
        assert_array_equal(result.plastic_strain[0, 0], direction * alpha / 512)
        data.update(plastic_strain=result.plastic_strain, equivalent_plastic_strain=result.equivalent_plastic_strain)


def test_pure_shear(dtype):
    data = reference_inputs(dtype)
    data['strain'][0, 0, 0, 1] = data['strain'][0, 0, 1, 0] = 1 / 128
    data.update(yield_stress=0, hardening_modulus=384)
    result = mpm_deviatoric_plasticity(**data)
    assert_array_equal(result.trial_equivalent, dtype(math.sqrt(12)))
    assert_array_equal(result.stress, data['strain'] * 128)
    assert_array_equal(result.plastic_strain, data['strain'] / 2)


@pytest.mark.parametrize('value', [-0.01, 0.0, 0.01])
def test_reference_hydrostatic(dtype, value):
    data = reference_inputs(dtype, 129)
    data.update(yield_stress=0, hardening_modulus=0)
    data['strain'][:] = np.eye(3) * value
    with np.errstate(all='raise'):
        result = mpm_deviatoric_plasticity(**data)
    for field in result[:-1]:
        assert_array_equal(field, 0)
    assert result.valid.all()


def test_zero_shear(dtype):
    data = reference_inputs(dtype)
    data.update(shear_modulus=0, yield_stress=0, hardening_modulus=0)
    data['strain'][..., 0, 0] = 0.01
    data['plastic_strain'][:] = np.diag([2, -1, -1]) / 512
    data['equivalent_plastic_strain'][:] = 1 / 256
    with np.errstate(all='raise'):
        result = mpm_deviatoric_plasticity(**data)
    assert result.valid.all()
    assert_array_equal(result.plastic_strain, data['plastic_strain'])
    assert_array_equal(result.equivalent_plastic_strain, data['equivalent_plastic_strain'])
    for field in (result.trial, result.increment, result.stress, result.grid_force):
        assert_array_equal(field, 0)


def test_reference_masks(dtype):
    data = reference_inputs(dtype, particles=4)
    data['strain'][..., 0, 0] = 6 / 256
    data['particle_valid'][0, 0] = False
    data['volume'][0, 1] = 0
    data['strain'][0, 2] = np.nan
    data['equivalent_plastic_strain'][0, :3] = 0.25
    data['node_index'][:] = -1
    data['neighbor_valid'][0, 3, :3] = False
    data['weight_gradient'][0, 3, 3] = 0
    result = mpm_deviatoric_plasticity(**data)
    assert_array_equal(result.valid, [[False, False, False, True]])
    assert_array_equal(result.equivalent_plastic_strain, [[0.25, 0.25, 0.25, 1 / 128]])
    assert_array_equal(result.stress[0, :3], 0)
    assert_array_equal(result.slot_force, 0)
    assert_array_equal(result.grid_force, 0)
    data['neighbor_valid'][0, 3, 0] = True
    for invalid in (-1, data['nnode']):
        data['node_index'][0, 3, 0] = invalid
        with pytest.raises(IndexError, match='active node'):
            mpm_deviatoric_plasticity(**data)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.material.mpm_deviatoric_plasticity.kernel import BINDING, build

    kernel = build(nparticle=5, nneighbor=3, nnode=4)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == len(BINDING.reads) + len(BINDING.writes)
    return kernel


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path, program):
    if request.param == 'level1':
        return program.simulate_batch
    from tests.support import compiled as compiled_support

    from tests.support.chip_probe import resources

    launches = count()
    compile_neff = compiled_support._compile_bir_to_neff

    def with_allocation_report(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

    monkeypatch.setattr(compiled_support, '_compile_bir_to_neff', with_allocation_report)

    def compiled(*args):
        folder = tmp_path / str(next(launches))
        folder.mkdir()
        neff, outputs = compiled_support.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak
        assert stats['instructions']['DMA'] <= program.instructions['DMA']
        return outputs

    return compiled


def kernel_inputs(count):
    rng = np.random.default_rng(120)
    shape = (count, 5)
    strain = rng.uniform(-.02, .02, (*shape, 3, 3)).astype(np.float32)
    strain += strain.swapaxes(-1, -2).copy()
    index = np.tile(np.array([[0, 1, 0], [1, 1, 2], [0, 2, 1], [2, 0, 1], [0, 0, 0]], np.int32), (count, 1, 1))
    index[:, 0, 1] = np.arange(count) % 3
    history = np.zeros_like(strain)
    history[..., 1, 2] = history[..., 2, 1] = .003

    def field(values):
        return np.broadcast_to(np.asarray(values, np.float32), shape).copy()

    return dict(strain=strain, plastic_strain=history, equivalent_plastic_strain=field(.01),
                volume=rng.uniform(.1, .8, shape).astype(np.float32), shear_modulus=field([0, 21.4, 42.7, 72.3, 103.5]),
                yield_stress=field([0, 0, 20, .5, 1]), hardening_modulus=field([0, 0, 128, 0, 35]),
                node_index=index, weight_gradient=rng.uniform(-1, 1, (*index.shape, 3)).astype(np.float32),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones(index.shape, bool))


def check(program, launch, data, reference=None):
    expected = mpm_deviatoric_plasticity(**(data if reference is None else reference), nnode=4)
    assert expected._fields == program.writes
    count = len(data['strain'])
    chunks = [launch(*args) for args in program.batches(SimpleNamespace(nenv=count, **data))]
    assert len(chunks) == (count + 127) // 128
    scale = np.zeros_like(expected.grid_force, dtype=np.float64)
    env, particle, slot = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
    np.add.at(scale, (env, data['node_index'][env, particle, slot]), abs(expected.slot_force[env, particle, slot]))
    actual = {}
    for name, target, parts in zip(program.writes, expected, zip(*chunks, strict=True), strict=True):
        physical = np.concatenate(parts).reshape(-1, *target.shape[1:])
        value = actual[name] = physical[:count]
        padding = physical[count:]
        np.testing.assert_array_equal(padding, np.broadcast_to(value[0], padding.shape), strict=True)
        if name == 'valid':
            np.testing.assert_array_equal(value, target.astype(np.int32), strict=True)
            continue
        assert value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        magnitude = scale if name == 'grid_force' else abs(target.astype(np.float64))
        bound = 16 * np.finfo(np.float32).eps * (magnitude[finite] + 1)
        ratio = abs(value[finite].astype(np.float64) - target[finite]) / bound
        worst = ratio.max(initial=0.)
        assert worst <= 1, name
        if name != 'grid_force':
            np.testing.assert_array_equal(value[~expected.valid], target[~expected.valid])
    return actual, expected


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_kernel_shared_nodes(program, launch, count):
    data = kernel_inputs(count)
    actual, _ = check(program, launch, data)
    assert np.any(actual['grid_force'][:, 0])
    np.testing.assert_array_equal(actual['grid_force'][:, 3], 0)


@pytest.mark.simulator
def test_kernel_masks(program, launch):
    data = kernel_inputs(7)
    data['particle_valid'][:, 0] = False
    data['volume'][:, 1] = 0
    data['node_index'][:, :2] = -1
    data['weight_gradient'][:, :2] = np.nan
    data['strain'][0, 2, 1, 0] = np.nan
    data['plastic_strain'][1, 2, 0, 2] = np.inf
    data['equivalent_plastic_strain'][2, 2] = np.nan
    data['volume'][3, 2] = np.inf
    data['shear_modulus'][4, 2] = -1
    data['hardening_modulus'][5, 2] = np.nan
    data['yield_stress'][6, 2] = -1
    data['neighbor_valid'][:, 3] = False
    data['weight_gradient'][:, 3] = np.nan
    data['node_index'][:, 3:] = 99
    data['weight_gradient'][:, 4] = 0
    actual, _ = check(program, launch, data)
    np.testing.assert_array_equal(actual['grid_force'], 0)
    assert np.any(actual['increment'][:, 3:] > 0)


@pytest.mark.simulator
def test_cycle(program, launch):
    data = kernel_inputs(1)
    for name in ('strain', 'plastic_strain', 'equivalent_plastic_strain'):
        data[name].fill(0)
    data.update(shear_modulus=128, hardening_modulus=128, yield_stress=2)
    reference = data.copy()
    for axial, alpha in ((6, 2), (3, 2), (5, 2), (6, 2), (10, 4)):
        data['strain'][..., 0, 0] = axial / 256
        actual, expected = check(program, launch, data, reference)
        np.testing.assert_array_equal(expected.equivalent_plastic_strain, alpha / 256)
        for name in ('plastic_strain', 'equivalent_plastic_strain'):
            data[name] = actual[name]
            reference[name] = getattr(expected, name)


@pytest.mark.simulator
def test_material_switch(program, launch):
    data = kernel_inputs(7)
    before, _ = check(program, launch, data)
    data['yield_stress'][:, 2] = .1
    data['hardening_modulus'][:, 2] = 2
    data['shear_modulus'][:, 2] = 91
    after, _ = check(program, launch, data)
    np.testing.assert_array_equal(before['increment'][:, 2], 0)
    assert np.all(after['increment'][:, 2] > 0)


@pytest.mark.simulator
def test_kernel_hydrostatic(program, launch):
    data = kernel_inputs(7)
    data['strain'][:] = np.eye(3) * .012
    for name in ('plastic_strain', 'equivalent_plastic_strain', 'yield_stress', 'hardening_modulus'):
        data[name].fill(0)
    actual, _ = check(program, launch, data)
    for name in program.writes[:-1]:
        np.testing.assert_array_equal(actual[name], 0)


@pytest.mark.simulator
def test_empty_slots(program, launch):
    data = kernel_inputs(7)
    data['particle_valid'].fill(False)
    data['strain'].fill(np.nan)
    data['node_index'].fill(-1)
    data['weight_gradient'].fill(np.inf)
    actual, _ = check(program, launch, data)
    np.testing.assert_array_equal(actual['grid_force'], 0)


@pytest.mark.simulator
def test_bad_index(program, launch, request):
    data = kernel_inputs(7)
    data['node_index'][0, 0, 0] = -1
    data['node_index'][1, 3, 1] = 4
    with pytest.raises(IndexError, match='active node'):
        mpm_deviatoric_plasticity(**data, nnode=4)
    args = next(program.batches(SimpleNamespace(nenv=7, **data)))
    if request.node.callspec.params['launch'] == 'level1':
        with pytest.raises(IndexError, match='active node'):
            launch(*args)
    else:
        status = launch(*args)[-1][:7, 0, :, 0]
        expected = np.ones((7, 5), np.int32)
        expected[0, 0] = expected[1, 3] = -1
        np.testing.assert_array_equal(status, expected, strict=True)
