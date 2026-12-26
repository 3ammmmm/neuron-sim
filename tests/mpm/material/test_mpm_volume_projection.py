"""Check all seven volume-projection fields, including physical padding and inactive lanes.

The compiled cases run the lowered trn2 program on the same runtime stencils as level one.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_volume_projection.reference import mpm_volume_projection


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_scene(dtype, environments=1):
    shape = (environments, 4)
    gradient = np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy()
    gradient[..., 0, 0] = [1, 11, 2, 22]
    gradient[..., 0, 1] = [0.25, -1, 2, 0.5]
    gradient[..., 1, 2] = -0.5
    return dict(deformation_gradient=gradient, reference_volume=np.array([1, 3, 1, 3], dtype),
                material=np.tile([0, 0, 2, 2], (environments, 1)),
                node_index=np.tile([[2, 0, 2], [0, 2, 0]], (environments, 2, 1)),
                weight=np.tile(np.array([0.25, 0.25, 0.5], dtype), (*shape, 1)),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool),
                nnode=4, nmaterial=3)


def matrix_reference(data, determinant):
    gradient = data['deformation_gradient'].astype(np.float64)
    shape = determinant.shape
    volume = np.broadcast_to(data['reference_volume'], shape).astype(np.float64)
    matrix = np.zeros((*shape, data['nnode'], data['nmaterial']))
    for env, particle, slot in np.ndindex(data['weight'].shape):
        node = data['node_index'][env, particle, slot]
        phase = data['material'][env, particle]
        matrix[env, particle, node, phase] += data['weight'][env, particle, slot]
    transfer = matrix.reshape(*shape, -1)
    scatter = transfer.transpose(0, 2, 1)
    denominator = scatter @ volume[..., None]
    numerator = scatter @ (volume * determinant)[..., None]
    average = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    projected = (transfer @ average)[..., 0] / transfer.sum(axis=-1)
    target = determinant + np.asarray(data['strength'], np.float64) * (projected - determinant)
    corrected = gradient * np.cbrt(target / determinant)[..., None, None]
    grid_shape = (shape[0], data['nnode'], data['nmaterial'])
    return (denominator.reshape(grid_shape), numerator.reshape(grid_shape), average.reshape(grid_shape),
            projected, corrected, target, np.zeros(shape, bool))


def check_matrix(data, determinant):
    expected = matrix_reference(data, determinant)
    actual = mpm_volume_projection(**data)
    dtype = data['deformation_gradient'].dtype
    maximum = 0.0
    for value, reference in zip(actual, expected, strict=True):
        assert value.shape == reference.shape
        if reference.dtype == bool or dtype == np.float64:
            np.testing.assert_array_equal(value, reference, strict=True)
        else:
            assert value.dtype == np.float32
            bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
            error = np.abs(value - reference) / bound
            assert np.all(error <= 1)
            maximum = max(maximum, error.max())
    return actual


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize('strength', [0, 0.375, 1])
def test_matrix(dtype, environments, strength):
    data = reference_scene(dtype, environments)
    data['strength'] = strength
    gradient = data['deformation_gradient']
    gradient[..., 0, 0] += np.arange(environments)[:, None] / 8
    before = gradient.copy()
    result = check_matrix(data, before[..., 0, 0].astype(np.float64))
    np.testing.assert_array_equal(gradient, before)
    for grid in result[:3]:
        np.testing.assert_array_equal(grid[:, [1, 3]], 0)
        np.testing.assert_array_equal(grid[..., 1], 0)
    if strength == 0:
        np.testing.assert_array_equal(result.deformation_gradient, before, strict=True)
        np.testing.assert_array_equal(result.volume_ratio, before[..., 0, 0], strict=True)


def test_random_full_matrices_float32():
    rng = np.random.default_rng(2507)
    data = reference_scene(np.float32, 129)
    gradient = data['deformation_gradient']
    gradient[:] = np.eye(3) + rng.uniform(-0.25, 0.25, gradient.shape)
    data['weight'][:] = rng.uniform(0.01, 1, data['weight'].shape)
    data['reference_volume'] = rng.uniform(0.1, 4, gradient.shape[:2]).astype(np.float32)
    data['strength'] = rng.random(gradient.shape[:2], dtype=np.float32)
    check_matrix(data, np.linalg.det(gradient.astype(np.float64)))


@pytest.mark.parametrize('kind', ['uniform', 'shear'])
def test_constant_volume(dtype, kind):
    data = reference_scene(dtype)
    gradient = data['deformation_gradient']
    if kind == 'uniform':
        gradient[:] = [[0, -2, 0], [1, 0, 0], [0, 0, 1.5]]
    else:
        gradient[..., 0, 0] = 1
    data['neighbor_valid'][0, 1, 2] = False
    data['node_index'][0, 1, 2] = -1
    before = gradient.copy()
    result = mpm_volume_projection(**data)
    np.testing.assert_array_equal(result.deformation_gradient, before, strict=True)
    np.testing.assert_array_equal(result.volume_ratio, 3 if kind == 'uniform' else 1)
    np.testing.assert_array_equal(result.projected_volume_ratio, result.volume_ratio)
    assert not result.invalid.any()


def test_exact_isochoric_part_and_material_isolation(dtype):
    data = reference_scene(dtype)
    data['node_index'].fill(1)
    data['reference_volume'][:] = [8, 1, 1, 1]
    gradient = data['deformation_gradient']
    gradient[0, 0] = [[0, -1, 0.5], [1, 0, 0], [0, 0, 1]]
    gradient[0, 1] = [[4, 0, 0], [-2, 4, 0], [1, 2, 4]]
    gradient[0, 2:, 0, 0] = 3
    expected = gradient.copy()
    expected[0, 0] *= 2
    expected[0, 1] /= 2
    result = mpm_volume_projection(**data)
    np.testing.assert_array_equal(result.deformation_gradient, expected, strict=True)
    np.testing.assert_array_equal(result.volume_ratio, [[8, 8, 3, 3]])
    np.testing.assert_array_equal(result.grid_weight[0, 1], [9, 0, 2])
    np.testing.assert_array_equal(result.grid_volume[0, 1], [72, 0, 6])


@pytest.mark.parametrize('field', ['determinant', 'reference_volume'])
@pytest.mark.parametrize('bad', [0, -2, np.nan, np.inf])
def test_invalid_particle(dtype, field, bad):
    data = reference_scene(dtype)
    if field == 'determinant':
        data['deformation_gradient'][0, 1, 0, 0] = bad
    else:
        data[field][1] = bad
    data['particle_valid'][0, 2] = False
    data['material'][0, 2] = -1
    data['node_index'][0, 1] = 99
    data['neighbor_valid'][0, 3] = False
    before = data['deformation_gradient'].copy()
    with np.errstate(all='raise'):
        result = mpm_volume_projection(**data)
    np.testing.assert_array_equal(result.invalid, [[False, True, True, True]])
    np.testing.assert_array_equal(result.deformation_gradient, before, strict=True)
    np.testing.assert_array_equal(result.volume_ratio, before[..., 0, 0], strict=True)
    np.testing.assert_array_equal(result.projected_volume_ratio, [[1, 0, 0, 0]])
    np.testing.assert_array_equal(result.grid_weight.sum(), 1)
    np.testing.assert_array_equal(result.grid_volume_ratio[0, :, 0], [1, 0, 1, 0])


def test_no_support(dtype):
    data = reference_scene(dtype)
    data['weight'][:] = [0, -1, np.nan]
    data['node_index'].fill(-1)
    with np.errstate(all='raise'):
        result = mpm_volume_projection(**data)
    assert result.invalid.all()
    for value in result[:4]:
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.deformation_gradient, data['deformation_gradient'], strict=True)
    np.testing.assert_array_equal(result.volume_ratio, [[1, 11, 2, 22]])


@pytest.mark.parametrize(('field', 'bad'), [('material', -1), ('material', 3), ('node_index', -1), ('node_index', 4)])
def test_active_index(dtype, field, bad):
    data = reference_scene(dtype)
    data[field].flat[0] = bad
    with pytest.raises(IndexError):
        mpm_volume_projection(**data)


@pytest.mark.parametrize('strength', [-0.1, 1.1, np.nan])
def test_invalid_strength(dtype, strength):
    with pytest.raises(ValueError, match='strength'):
        mpm_volume_projection(**reference_scene(dtype), strength=strength)


CASES = [('shared', 1), ('shared', 7), ('shared', 129), ('switch', 129), ('zero', 7),
         ('mixed', 7), ('disabled', 7), ('empty', 1), ('weights', 7), ('volume', 7),
         ('negative', 1), ('singular', 7), ('nan', 7), ('infinite', 7), ('dense', 129), ('single', 1),
         ('wide', 7)]


def scene(case, nenv):
    env = np.arange(nenv, dtype=np.int32)
    shape = (nenv, 4)
    gradient = np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy()
    gradient[..., 0, 0] = [1, 8, 2, 4]
    gradient[:, 1, 0, 0] += env / 128
    gradient[..., 0, 1] = [.25, -.5, .75, 1.25]
    gradient[..., 1, 2] = -.25
    volume = np.tile(np.array([1, 3, 2, .5], np.float32), (nenv, 1))
    material = np.tile(np.array([0, 0, 1, 1], np.int32), (nenv, 1))
    nodes = np.tile(np.array([[0, 1, 0], [1, 0, 2], [0, 1, 0], [1, 2, 1]], np.int32), (nenv, 1, 1))
    nodes[:, 0, 1] = (env + 1) % 3
    weights = np.tile(np.array([[.25, .5, 1], [.5, .75, .25], [2, .25, .5], [.5, .25, 1]], np.float32),
                      (nenv, 1, 1))
    particles = np.ones(shape, bool)
    neighbors = np.ones_like(nodes, bool)
    strength = np.ones(shape, np.float32)
    if case == 'switch':
        material[:, 1] = env % 2
        material[-1, 0] = 1
    elif case == 'zero':
        strength.fill(0)
    elif case == 'mixed':
        strength[:] = [0, .375, .7, 1]
        neighbors[:, 1, 0] = False
        nodes[:, 1, 0] = -1
    elif case == 'disabled':
        particles[:, 0] = False
        material[:, 0] = -1
        neighbors[:, 3] = False
        nodes[:, 3] = 99
    elif case == 'empty':
        neighbors.fill(False)
        nodes.fill(-1)
    elif case == 'weights':
        weights[:, 0] = [0, -1, np.nan]
        weights[:, 1, :2] = [np.inf, -np.inf]
        nodes[:, 0] = 77
    elif case == 'volume':
        volume[:, :3] = [0, -1, np.nan]
        volume[0, 3] = np.inf
    elif case in ('negative', 'singular', 'nan', 'infinite'):
        gradient[:, 1, 0, 0] = {'negative': -2, 'singular': 0, 'nan': np.nan, 'infinite': np.inf}[case]
        nodes[:, 1] = -1
    elif case == 'wide':
        gradient[:, 0, 0, 0] = 2.**-80
        gradient[:, 3, 0, 0] = 2.**70
    elif case == 'dense':
        rng = np.random.default_rng(125)
        gradient += rng.uniform(-.22, .22, gradient.shape).astype(np.float32)
        strength[:] = rng.random(shape, dtype=np.float32)
        volume[:] = rng.uniform(.05, 2, shape)
        weights[:] = rng.random(weights.shape, dtype=np.float32)
        material[:] = rng.integers(0, 2, shape)
        nodes[:] = rng.integers(0, 3, nodes.shape)
    elif case == 'single':
        nodes = nodes[..., :1]
        weights = weights[..., :1]
        neighbors = neighbors[..., :1]
        material.fill(0)
    return SimpleNamespace(nenv=nenv, deformation_gradient=gradient, reference_volume=volume, material=material,
                           node_index=nodes, weight=weights, particle_valid=particles, neighbor_valid=neighbors,
                           strength=strength)


def check(case, nenv, launch, group=1):
    from neuron_sim.mpm.material.mpm_volume_projection import kernel as projection
    from neuron_sim.runtime.conv import CAPACITY

    data = scene(case, nenv)
    sizes = dict(nnode=3, nmaterial=1 if case == 'single' else 2)
    expected = mpm_volume_projection(**{name: getattr(data, name) for name in projection.BINDING.reads}, **sizes)
    kernel = projection.build(G=group, nparticle=data.weight.shape[1], nneighbor=data.weight.shape[2], **sizes)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 15
    assert kernel.writes == expected._fields
    worst = (0., '', 0)
    batches = list(kernel.batches(data))
    size = 128 * group
    assert len(batches) == (nenv + size - 1) // size
    for batch, args in enumerate(batches):
        outputs = launch(kernel, args, batch)
        rows = batch * size + np.arange(size)
        rows[rows >= nenv] = 0
        unchanged = (expected.invalid | (data.strength == 0))[rows]
        for name, physical, reference in zip(kernel.writes, outputs, expected, strict=True):
            wanted = reference[rows]
            tail = wanted.shape[1:] if name.startswith('grid_') else (wanted.shape[1], 9 if wanted.ndim == 4 else 1)
            assert physical.shape == (128, group, *tail)
            actual = physical.reshape(wanted.shape)
            if name == 'invalid':
                np.testing.assert_array_equal(actual, wanted.astype(np.int32), strict=True)
                continue
            assert actual.dtype == np.float32
            finite = np.isfinite(wanted)
            np.testing.assert_array_equal(actual[~finite], wanted[~finite])
            if name in ('deformation_gradient', 'volume_ratio'):
                fixed = unchanged & np.isfinite(wanted) if wanted.ndim == 2 else unchanged
                np.testing.assert_array_equal(actual[fixed].view(np.uint32), wanted[fixed].view(np.uint32))
            else:
                np.testing.assert_array_equal(actual[wanted == 0], 0.)
            target = wanted[finite].astype(np.float64)
            error = abs(actual[finite] - target) / ((abs(target) + 1) * (16 * np.finfo(np.float32).eps))
            maximum = error.max(initial=0.)
            assert maximum <= 1., (name, maximum)
            if maximum > worst[0]:
                location = np.unravel_index(np.flatnonzero(finite)[error.argmax()], wanted.shape)
                worst = (float(maximum), name, int(rows[location[0]]))


def simulate(kernel, args, batch):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return kernel.simulate_batch(*args)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_projection(case, nenv):
    check(case, nenv, simulate)


@pytest.mark.simulator
def test_multiple_groups():
    check('dense', 257, simulate, group=2)


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_compiled_projection(case, nenv, monkeypatch, tmp_path):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    def launch(kernel, args, batch):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = instruction_counts(folder)
        assert counts['GATHER'] == kernel.G
        assert counts['TENSOR_REDUCE'] > 0
        return outputs

    check(case, nenv, launch)
