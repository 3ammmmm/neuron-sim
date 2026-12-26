"""Closed-form relaxation and particle-by-particle virtual work.

The kernel cases compare both NKI execution paths with independent float32 viscoelastic-history trajectories.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_viscoelastic_history.reference import run
from neuron_sim.mpm.material.mpm_viscoelastic_history import reference as kernel_reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, environments=1, particles=1):
    shape = (environments, particles)
    gradients = [[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    return dict(deformation_gradient=np.broadcast_to(np.diag([1.5, 1, 1]), (*shape, 3, 3)).astype(dtype),
                internal_strain=np.zeros((*shape, 3, 3), dtype), reference_volume=np.full(shape, 0.5, dtype),
                material=np.zeros(shape, np.int32), lame_lambda=2, shear_modulus=1, branch_modulus=4,
                relaxation_time=1, dt=dtype(math.log(2)), nnode=5, particle_valid=np.ones(shape, bool),
                node_index=np.broadcast_to(np.arange(4, dtype=np.int32), (*shape, 4)).copy(),
                weight_gradient=np.broadcast_to(gradients, (*shape, 4, 3)).astype(dtype),
                neighbor_valid=np.ones((*shape, 4), bool))


@pytest.mark.parametrize('time', [0.5, 1, 2])
def test_hold_and_unload(dtype, time):
    data = scene(dtype)
    data.update(relaxation_time=time, dt=dtype(2 * math.log(2)))
    strain = 5 / 8
    for frame in range(1, 5):
        result = run(**data)
        remaining = strain * 2 ** (-2 * frame / time)
        history = strain - remaining
        axial = 4 * strain + 8 * remaining
        np.testing.assert_array_equal(result.internal_strain[0, 0], np.diag([history, 0, 0]))
        np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([axial, 2 * strain, 2 * strain]))
        np.testing.assert_array_equal(result.grid_force[0, 1], [-1.125 * axial, 0, 0])
        data['internal_strain'] = result.internal_strain
    data['deformation_gradient'][:] = np.eye(3)
    for frame in range(1, 4):
        result = run(**data)
        residual = history * 2 ** (-2 * frame / time)
        np.testing.assert_array_equal(result.internal_strain[0, 0], np.diag([residual, 0, 0]))
        np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([-8 * residual, 0, 0]))
        np.testing.assert_array_equal(result.grid_force[0, 1], [4 * residual, 0, 0])
        data['internal_strain'] = result.internal_strain


def test_rigid_rotation(dtype):
    data = scene(dtype)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype)
    data['deformation_gradient'][:] = rotation
    result = run(**data)
    assert result.valid.item()
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)

    data['deformation_gradient'][0, 0, 0, 0] = 0.5
    data['internal_strain'][:] = np.diag([0.25, 0, 0])
    base = run(**data)
    data['deformation_gradient'] = rotation @ data['deformation_gradient']
    data['weight_gradient'] = data['weight_gradient'] @ rotation.T
    rotated = run(**data)
    for actual, original in zip(rotated[:3], base[:3], strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(rotated.kirchhoff, rotation @ base.kirchhoff @ rotation.T)
    np.testing.assert_array_equal(rotated.grid_force, base.grid_force @ rotation.T)


def test_pure_elastic(dtype):
    data = scene(dtype)
    data.update(branch_modulus=0, relaxation_time=np.nan)
    data['internal_strain'][:] = 7
    result = run(**data)
    assert result.valid.item()
    np.testing.assert_array_equal(result.internal_strain, 7)
    np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([2.5, 1.25, 1.25]))
    np.testing.assert_array_equal(result.grid_force[0, 0], [2.8125, 0.625, 0.625])


def test_missing_support_and_zero_step(dtype):
    data = scene(dtype, 2)
    data['dt'] = np.array([0, math.log(2)], dtype)
    data['neighbor_valid'][1] = False
    data['node_index'][1] = -1
    data['node_index'][0, 0, 3] = 99
    data['weight_gradient'][0, 0, 3] = 0
    result = run(**data)
    assert result.valid.all()
    np.testing.assert_array_equal(result.internal_strain[:, 0, 0, 0], [0, 5 / 16])
    np.testing.assert_array_equal(result.second_piola[:, 0, 0, 0], [7.5, 5])
    np.testing.assert_array_equal(result.grid_force[1], 0)
    np.testing.assert_array_equal(result.grid_force[0, 1], [-8.4375, 0, 0])


@pytest.mark.parametrize('node', [-1, 5])
def test_active_bounds(dtype, node):
    data = scene(dtype)
    data['node_index'][0, 0, 2] = node
    with pytest.raises(IndexError, match='active node'):
        run(**data)


def test_failed_particles(dtype):
    data = scene(dtype, particles=11)
    data['internal_strain'][:] = 0.125
    data['particle_valid'][0, 0] = False
    data['deformation_gradient'][0, 1:5, 0, 0] = [0, -1, np.nan, np.inf]
    data['material'][0, 5:9] = [-1, 3, 1, 2]
    data.update(branch_modulus=[4, 4, -1], relaxation_time=[1, 0, 1])
    data['reference_volume'][0, 9] = 0
    data['node_index'][0, :10] = -1
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.valid[0], [False] * 10 + [True])
    np.testing.assert_array_equal(result.internal_strain[0, :10], 0.125)
    for field in (result.strain, result.second_piola, result.kirchhoff, result.slot_force):
        np.testing.assert_array_equal(field[0, :10], 0)
    np.testing.assert_array_equal(result.grid_force[0, 1], [-5.0625, 0.375, 0.375])


def reference(data):
    shape = data['material'].shape
    strain, history, stress, spatial = np.zeros((4, *shape, 3, 3))
    slots = np.zeros(data['weight_gradient'].shape)
    grid = np.zeros((shape[0], data['nnode'], 3))
    magnitude = np.zeros_like(grid)
    for env, particle in np.ndindex(shape):
        key = env, particle
        group = data['material'][key]
        columns = data['deformation_gradient'][key].astype(float).T
        old = data['internal_strain'][key].astype(float)
        decay = math.exp(-float(data['dt'][env]) / data['relaxation_time'][group])
        for row, col in np.ndindex(3, 3):
            strain[key][row, col] = (columns[row].dot(columns[col]) - int(row == col)) / 2
        transient = decay * (strain[key] - old)
        history[key] = strain[key] - transient if data['branch_modulus'][group] else old
        stress[key] = 2 * (data['shear_modulus'][group] * strain[key] + data['branch_modulus'][group] * transient)
        stress[key] += data['lame_lambda'][group] * np.trace(strain[key]) * np.eye(3)
        for row, col in np.ndindex(3, 3):
            spatial[key] += stress[key][row, col] * np.outer(columns[row], columns[col])
        for slot, slope in enumerate(data['weight_gradient'][key].astype(float)):
            if not data['neighbor_valid'][key][slot]:
                continue
            node = data['node_index'][key][slot]
            for axis in range(3):
                variation = np.outer(columns[:, axis], columns @ slope)
                work = np.sum(stress[key] * (variation + variation.T)) / 2
                slots[key][slot, axis] = -data['reference_volume'][key] * work
            grid[env, node] += slots[key][slot]
            magnitude[env, node] += abs(slots[key][slot])
    return (strain, history, stress, spatial, slots, grid), magnitude


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_grid(dtype, environments):
    data = scene(dtype, environments, 5)
    rng = np.random.default_rng(26)
    data.update(lame_lambda=[1, 2, 0], shear_modulus=[1, 0.5, 2], branch_modulus=[2, 1, 0],
                relaxation_time=[1, 0.5, 1], dt=np.full(environments, math.log(2), dtype))
    data['material'][:] = (np.arange(environments)[:, None] + np.arange(5)) % 3
    data['node_index'][:] = [2, 0, 2, 1]
    data['neighbor_valid'][:, 3, 1] = False
    data['node_index'][:, 3, 1] = -1
    data['reference_volume'][:] = rng.integers(1, 5, size=(environments, 5)) / 4
    matrices = rng.integers(-1, 2, size=(environments, 5, 3, 3))
    data['internal_strain'][:] = (matrices + matrices.swapaxes(-1, -2)) / 16
    if dtype == np.float32:
        data['dt'][:] = rng.uniform(0.01, 1.5, size=environments)
        data['deformation_gradient'][:] = np.eye(3) + rng.uniform(-0.15, 0.15, size=matrices.shape)
    else:
        data['deformation_gradient'][:] = np.eye(3) + matrices / 4
    expected, magnitude = reference(data)
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = run(**data)
    for name, original in before.items():
        np.testing.assert_array_equal(data[name], original)
    np.testing.assert_array_equal(result.valid, data['particle_valid'], strict=True)
    for name, actual, target in zip(result._fields[:-1], result[:-1], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            if name == 'internal_strain':
                elastic = data['material'] == 2
                np.testing.assert_array_equal(actual[elastic], data['internal_strain'][elastic])
            scale = magnitude if name == 'grid_force' else abs(target)
            ratio = abs(actual - target) / (16 * np.finfo(np.float32).eps * (scale + 1))
            assert ratio.max() <= 1


def _scene(nenv):
    shape = (nenv, 6)
    env = np.arange(nenv)[:, None]
    particle = np.arange(6)[None, :]
    matrix = np.broadcast_to(np.eye(3), (*shape, 3, 3)).astype(np.float32)
    matrix[..., 0, 0] += ((env + particle) % 7 - 2) / 16
    matrix[..., 1, 2] = ((3 * env + particle) % 5 - 2) / 16
    matrix[..., 2, 0] = (particle - 3) / 32
    history = np.full_like(matrix, 0.015625)
    history[..., 1, 1] = (particle + env % 3) / 64
    nodes = ((env + particle)[..., None] + [0, 1, 2, 3]) % 5
    gradients = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    return dict(deformation_gradient=matrix, internal_strain=history,
                reference_volume=((1 + (env + particle) % 3) / 8).astype(np.float32),
                material=((env + particle) % 3).astype(np.int32), lame_lambda=[1, 2, 0.5], shear_modulus=1.25,
                branch_modulus=[2, 0.75, 1], relaxation_time=[0.3, 1.5, 2.75],
                dt=(0.15 + np.arange(nenv) % 7 / 16).astype(np.float32), node_index=nodes.astype(np.int32),
                weight_gradient=np.broadcast_to(gradients, (*shape, 4, 3)).copy(),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones(nodes.shape, bool), nnode=6)


def _case(name, nenv):
    data = _scene(nenv)
    if name == 'shared':
        data['node_index'][:] = [0, 2, 2, 2]
        data['node_index'][-1, -1] = [0, 0, 1, 2]
    elif name == 'unsupported':
        data['neighbor_valid'][:, ::2] = False
        data['node_index'][:, ::2] = -1
        data['weight_gradient'][:, ::2] = np.nan
        data['weight_gradient'][:, :, 3] = 0
        data['node_index'][:, :, 3] = 99
    elif name == 'elastic':
        data.update(branch_modulus=[0, 1, 0], relaxation_time=[np.nan, 0.5, -1])
        data['internal_strain'][data['material'] == 0] = np.nan
    elif name == 'zero':
        data['dt'][:] = 0
    elif name == 'tiny':
        data['dt'][:] = 1e-6
        data['internal_strain'][:] = 0
    elif name == 'relaxed':
        data['dt'][:] = 320
    elif name == 'bad_geometry':
        data['deformation_gradient'][:, :4, 0] = 0
        data['deformation_gradient'][:, :4, 0, 0] = [0, -1, np.nan, np.inf]
        data['particle_valid'][:, 4] = False
        data['node_index'][:, :5] = -1
    elif name == 'bad_material':
        data['material'][:] = [-1, 3, 1, 2, 0, 0]
        data.update(relaxation_time=[1, 0, 2], shear_modulus=[1, 1, -1])
        data['internal_strain'][:, 4, 1, 1] = np.inf
    elif name == 'bad_volume':
        data['reference_volume'][:, :4] = [0, -1, np.inf, np.nan]
        data['dt'][:3] = [-1, np.inf, np.nan]
    elif name == 'rotation':
        data['deformation_gradient'][:] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        data['internal_strain'][:] = 0
    elif name == 'cycle':
        data['deformation_gradient'][:] = np.diag([1.5, 1, 1])
        data['internal_strain'][:] = 0
        data.update(dt=np.float32(np.log(2)), relaxation_time=[0.5, 1, 2])
    elif name == 'single':
        for field in ('material', 'deformation_gradient', 'internal_strain', 'reference_volume', 'particle_valid'):
            data[field] = data[field][:, :1]
        for field in ('node_index', 'neighbor_valid', 'weight_gradient'):
            data[field] = data[field][:, :1, :1]
        data.update(lame_lambda=2, branch_modulus=1, relaxation_time=0.5, nnode=1)
    return data


def _check(actual, expected, data, frame, incoming):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    step = np.broadcast_to(data['dt'], (len(expected.valid),))[:, None]
    branch = np.atleast_1d(data['branch_modulus'])
    frozen = ~expected.valid | (step == 0) | (branch[np.clip(data['material'], 0, len(branch) - 1)] == 0)
    np.testing.assert_array_equal(actual.internal_strain[frozen].view(np.uint32), incoming[frozen].view(np.uint32))
    for field in expected._fields[:-1]:
        result, target = getattr(actual, field), getattr(expected, field)
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        assert np.isfinite(result[finite]).all()
        if field not in ('internal_strain', 'grid_force'):
            np.testing.assert_array_equal(result[~expected.valid], 0)
        if field == 'grid_force':
            scale = np.zeros(target.shape, np.float64)
            indices = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
            np.add.at(scale, (indices[0], data['node_index'][indices]), np.abs(expected.slot_force[indices]))
            np.testing.assert_array_equal(result[scale == 0], 0)
            scale = frame * (scale + 1)
        else:
            scale = np.abs(target.astype(np.float64)) + 1
        error = np.abs(result[finite].astype(np.float64) - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * scale[finite])
        assert ratio.max(initial=0) <= 1, field


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('name', 'nenv'), [
    ('single', 1), ('mixed', 7), ('mixed', 129), ('shared', 1), ('shared', 129), ('unsupported', 7),
    ('elastic', 7), ('zero', 7), ('tiny', 7), ('relaxed', 7), ('bad_geometry', 7), ('bad_material', 7),
    ('bad_volume', 7), ('rotation', 7), ('cycle', 7), ('changing', 7),
])
def test_history(backend, name, nenv, tmp_path):
    from neuron_sim.mpm.material.mpm_viscoelastic_history import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    data = _case(name, nenv)
    model, state = device.prepare(**data)
    program = device.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    previous = {}
    incoming = data['internal_strain']
    for frame in range(1, 4 if name in ('cycle', 'changing') else 2):
        if name == 'cycle' and frame == 3:
            data['deformation_gradient'][:] = np.eye(3)
        if name == 'changing' and frame > 1:
            data['material'] = (data['material'] + 1) % 3
            data['node_index'] = (data['node_index'] + 1) % data['nnode']
            data['relaxation_time'] = [0.2 * frame, 0.8, 1.4]
            data['dt'] *= 0.5
            data['particle_valid'][:, 1] = frame == 3
        expected = kernel_reference.run(**data)
        if frame > 1:
            _, state = device.prepare(**data)
        batches = []
        for batch, args in enumerate(program.batches(state)):
            if frame > 1:
                args = (args[0], previous[batch], *args[2:])
            if backend == 'nki':
                outputs = program.simulate_batch(*args)
            else:
                from tests.support.compiled import compile_trn2

                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            previous[batch] = outputs[1]
            assert np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        fields = []
        for pieces, target in zip(zip(*batches, strict=True), expected, strict=True):
            assert all(piece.dtype == np.float32 and piece.shape[:2] == (128, 1) for piece in pieces)
            physical = np.concatenate(pieces).reshape(-1, *target.shape[1:])
            np.testing.assert_array_equal(physical[nenv:], np.broadcast_to(physical[0], physical[nenv:].shape))
            fields.append(physical[:nenv].astype(target.dtype, copy=False))
        actual = device.ViscoelasticResult(*fields)
        _check(actual, expected, data, frame, incoming)
        incoming = actual.internal_strain
        if name == 'cycle':
            axial = [0.3125, 0.46875, 0.234375][frame - 1]
            np.testing.assert_allclose(actual.internal_strain[0, 1, 0, 0], axial, rtol=0,
                                       atol=16 * np.finfo(np.float32).eps * (1 + axial))
        data['internal_strain'] = expected.internal_strain


@pytest.mark.simulator
def test_nki_public_trajectory(monkeypatch):
    from neuron_sim.mpm.material.mpm_viscoelastic_history import kernel as device

    data = _scene(129)
    numpy_ref = kernel_reference.run

    def forbidden(*args, **kwargs):
        pytest.fail('the kernel may not call the reference')

    monkeypatch.setattr(kernel_reference, 'run', forbidden)
    original = data['internal_strain'].copy()
    first = device.run(**data)
    np.testing.assert_array_equal(data['internal_strain'], original)
    _check(first, numpy_ref(**data), data, 1, original)
    data.update(internal_strain=first.internal_strain, dt=0.25, reference_volume=0.5)
    data['deformation_gradient'][:] = np.eye(3)
    _check(device.run(**data), numpy_ref(**data), data, 2, first.internal_strain)


@pytest.mark.simulator
@pytest.mark.parametrize('index', [-1, 6])
def test_nki_active_bounds(index):
    from neuron_sim.mpm.material.mpm_viscoelastic_history import kernel as device

    data = _scene(7)
    data['node_index'][-1, 0, 0] = index
    with pytest.raises(IndexError, match='active node'):
        device.run(**data)
