"""Known polar factors, quaternion rotation means and spatial stress references.

The kernel cases run the same dynamic histories through NKI and compiled trn2 instructions.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_history_remap.reference import mpm_history_remap


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def reference_check(dtype):
    peak = 0.0

    def compare(actual, expected):
        nonlocal peak
        assert actual.dtype == dtype
        expected = np.asarray(expected, dtype=float)
        assert actual.shape == expected.shape
        error = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert np.all(error <= 1), error.max()
        peak = max(peak, error.max(initial=0))

    yield compare


def rotation(quaternion):
    scalar, first, second, third = quaternion
    cross = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return np.eye(3) + 2 * cross @ (scalar * np.eye(3) + cross)


QUATERNIONS = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [1, -1, 0, 0]])
ROTATIONS = np.rint([rotation(row / np.linalg.norm(row)) for row in QUATERNIONS])
STRETCH = np.array([[[18, 1, 0], [1, 15, 0], [0, 0, 16]],
                    [[16, 0, 0], [0, 17, -2], [0, -2, 15]],
                    [[14, 0, 1], [0, 16, 0], [1, 0, 17]]]) / 16


def reference_scene(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], nenv, axis=0)

    plastic = batch([[[1, 1, 0], [1, -1, 0], [0, 0, 0]], np.diag([0, 2, -2]),
                     [[0, 0, 1], [0, 0, 0], [1, 0, 0]]]) / 64
    weights = batch([[1, 2, 3], [4, 1, 2], [2, 3, 1]])
    weights[:, 0, 1] += np.arange(nenv) / 32
    gradients = batch([[[1, 2, -1], [-2, 1, 3], [1, -3, -2]], [[0, 1, 2], [3, 0, -2], [-3, -1, 0]],
                       [[1, 0, 0], [0, -1, 0], [-1, 1, 0]]]) / 4
    return dict(deformation_gradient=batch(ROTATIONS @ STRETCH), plastic_strain=plastic,
                equivalent_plastic_strain=batch([0.125, 0.5, 0.25]), source_material=batch([5]*3, int),
                target_weight=weights, target_material=batch([5]*3, int), reference_volume=batch([0.5, 1, 0.75]),
                lame_lambda=batch([0.25, 0.5, 0.25]), shear_modulus=batch([0.5, 0.25, 0.375]),
                node_index=batch([[0, 1, 0], [2, 0, 1], [1, 2, 0]], int), weight_gradient=gradients,
                neighbor_valid=batch([[True]*3]*3, bool), nnode=4)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_matrix_reference(dtype, reference_check, nenv):
    data = reference_scene(dtype, nenv)
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = mpm_history_remap(**data)
    for key, original in before.items():
        np.testing.assert_array_equal(data[key], original)
    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, np.ones((nenv, 3), bool))
    grid = np.zeros((nenv, 4, 3))
    for env, target in np.ndindex(nenv, 3):
        row = env, target
        weights = data['target_weight'][row].astype(float)
        weights /= weights.sum()
        moment = sum(weight * np.outer(quat, quat) / (quat @ quat)
                     for weight, quat in zip(weights, QUATERNIONS, strict=True))
        frame = rotation(np.linalg.eigh(moment)[1][:, -1])
        gradient = frame @ sum(weights[index] * STRETCH[index] for index in range(3))
        plastic = sum(weights[index] * data['plastic_strain'][env, index].astype(float) for index in range(3))
        reference_check(result.deformation_gradient[row], gradient)
        reference_check(result.plastic_strain[row], plastic)
        reference_check(result.equivalent_plastic_strain[row], weights @ data['equivalent_plastic_strain'][env])
        left = gradient @ gradient.T
        trace = (np.trace(left) - 3) / 2
        stress = data['lame_lambda'][row] * trace * left + data['shear_modulus'][row] * (
            left @ left - left - 2 * gradient @ plastic @ gradient.T)
        reference_check(result.kirchhoff[row], stress)
        reference_check(result.piola[row], np.linalg.solve(gradient, stress.T).T)
        for slot, node in enumerate(data['node_index'][row]):
            force = -data['reference_volume'][row] * stress.dot(data['weight_gradient'][row][slot])
            reference_check(result.slot_force[row][slot], force)
            grid[env, node] += force
    reference_check(result.grid_force, grid)


def test_rigid_rotations(dtype, reference_check):
    data = reference_scene(dtype)
    data['deformation_gradient'][:] = ROTATIONS
    data['plastic_strain'].fill(0)
    result = mpm_history_remap(**data)
    assert result.valid.all()
    for gradient in result.deformation_gradient[0]:
        reference_check(gradient.T @ gradient, np.eye(3))
        reference_check(np.linalg.det(gradient), 1)
    for field in (result.piola, result.kirchhoff, result.slot_force, result.grid_force):
        reference_check(field, np.zeros_like(field))


def test_constant_and_split_merge(dtype, reference_check):
    data = reference_scene(dtype)
    gradient = data['deformation_gradient'][0, 1].astype(float)
    strain = (gradient.T @ gradient - np.eye(3)) / 2 - data['plastic_strain'][0, 1]
    piola = gradient @ (0.25 * np.trace(strain) * np.eye(3) + strain)
    stress = piola @ gradient.T
    data['target_weight'][:] = [[0, 2, 0], [0, 1, 0], [0, 7, 0]]
    split = mpm_history_remap(**data)
    assert split.valid.all()
    fields = ('deformation_gradient', 'plastic_strain', 'equivalent_plastic_strain')
    original = {name: data[name][:, 1:2].copy() for name in fields}
    for name in fields:
        expected = np.repeat(original[name], 3, axis=1)
        reference_check(getattr(split, name), expected)
        data[name] = getattr(split, name)
    data['target_weight'] = reference_scene(dtype)['target_weight'][:, :1]
    for name in ('target_material', 'reference_volume', 'lame_lambda', 'shear_modulus', 'node_index',
                 'weight_gradient', 'neighbor_valid'):
        data[name] = data[name][:, :1]
    merged = mpm_history_remap(**data)
    assert merged.valid.all()
    for name in fields:
        reference_check(getattr(merged, name), original[name])
    reference_check(merged.piola[0, 0], piola)
    reference_check(merged.kirchhoff[0, 0], stress)
    reference_check(merged.slot_force[0, 0], -0.5 * data['weight_gradient'][0, 0] @ stress.T)


def test_proper_rotation_projection(dtype, reference_check):
    data = reference_scene(dtype)
    data['deformation_gradient'][0] = [np.eye(3), np.diag([1, -1, -1]), np.diag([-1, 1, -1])]
    data['target_weight'][0] = [[2, 1, 1], [4, 3, 3], [3, 4, 3]]
    data['plastic_strain'].fill(0)
    result = mpm_history_remap(**data)
    assert result.valid.all()
    reference_check(result.deformation_gradient[0], [np.eye(3), np.eye(3), np.diag([1, -1, -1])])
    np.testing.assert_array_equal(result.grid_force, 0)


@pytest.mark.parametrize('fault', ['material', 'target', 'negative', 'nan', 'empty', 'inverted', 'singular',
                                   'nonfinite', 'plastic', 'trace', 'alpha', 'volume', 'ambiguous'])
def test_bad_row_isolated(dtype, fault):
    data = reference_scene(dtype)
    data['target_weight'][:] = [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
    if fault == 'material':
        data['source_material'][0, 1] = 7
    elif fault == 'target':
        data['target_material'][0, 0] = 6
    elif fault in ('negative', 'nan'):
        data['target_weight'][0, 0, 1] = -1 if fault == 'negative' else np.nan
    elif fault == 'empty':
        data['target_weight'][0, 0] = 0
    elif fault in ('inverted', 'singular', 'nonfinite'):
        scale = {'inverted': -1, 'singular': 0, 'nonfinite': np.inf}[fault]
        data['deformation_gradient'][0, 1] = np.diag([1, 1, scale])
    elif fault in ('plastic', 'trace'):
        data['plastic_strain'][0, 1, 0, int(fault == 'plastic')] = 1
    elif fault == 'alpha':
        data['equivalent_plastic_strain'][0, 1] = -1
    elif fault == 'volume':
        data['reference_volume'][0, 0] = 0
    else:
        data['deformation_gradient'][0, :2] = [np.eye(3), np.diag([-1, -1, 1])]
    data['node_index'][0, 0] = -1
    result = mpm_history_remap(**data)
    np.testing.assert_array_equal(result.valid, [[False, True, True]])
    for field in result[:-2]:
        np.testing.assert_array_equal(field[0, 0], 0)
    assert np.isfinite(result.grid_force).all() and np.any(result.grid_force)


def test_no_neighbors_and_bad_node(dtype):
    data = reference_scene(dtype)
    data['node_index'].fill(-1)
    data['neighbor_valid'].fill(False)
    data['weight_gradient'][0, 0, 0] = 0
    data['neighbor_valid'][0, 0, 0] = True
    result = mpm_history_remap(**data)
    assert result.valid.all() and np.any(result.kirchhoff)
    np.testing.assert_array_equal(result.grid_force, 0)
    data['neighbor_valid'][0, 1, 0] = True
    with pytest.raises(IndexError):
        mpm_history_remap(**data)


CASES = ('merge', 'split', 'rigid', 'projection', 'material', 'weight', 'history', 'parameters',
         'stencil', 'mixed', 'reordered', 'rectangular')


def kernel_scene(nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype=dtype)[None], nenv, axis=0)

    env = np.arange(nenv)
    random = np.random.default_rng(157)
    rotations = batch([np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1], [0, -1, 0]]])
    perturb = random.normal(0, .04, rotations.shape).astype(np.float32)
    stretch = np.eye(3, dtype=np.float32) + perturb + perturb.swapaxes(-1, -2)
    plastic = batch([[[1, 1, 0], [1, -1, 0], [0, 0, 0]], np.diag([0, 2, -2]),
                     [[0, 0, 1], [0, 0, 0], [1, 0, 0]]]) / 64
    weights = batch([[1, 2, 3], [4, 1, 2], [2, 3, 1]])
    weights[:, 0, 1] += env / 32
    indices = batch([[0, 1, 0], [2, 0, 1], [1, 2, 0]], np.int32)
    indices[:, 0, 0] = env % 3
    return dict(deformation_gradient=rotations @ stretch, plastic_strain=plastic,
                equivalent_plastic_strain=batch([.125, .5, .25]), source_material=batch([5] * 3, np.int32),
                target_weight=weights, target_material=batch([5] * 3, np.int32), reference_volume=batch([.5, 1, .75]),
                lame_lambda=batch([.25, .5, .25]), shear_modulus=batch([.5, .25, .375]), node_index=indices,
                weight_gradient=random.uniform(-.75, .75, (*indices.shape, 3)).astype(np.float32),
                neighbor_valid=np.ones_like(indices, bool), nnode=4)


def inputs(case):
    from neuron_sim.mpm.material.mpm_history_remap import kernel as device

    count = 129 if case in ('mixed', 'reordered') else 1 if case == 'merge' else 7
    data = kernel_scene(count)
    gradient, weight = data['deformation_gradient'], data['target_weight']
    if case in ('material', 'weight', 'history', 'mixed', 'reordered'):
        weight[:] = [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
    if case == 'split':
        weight[:] = [[0, 1, 0], [0, 7, 0], [2, 0, 0]]
    elif case == 'rigid':
        gradient[:] = [np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1], [0, -1, 0]]]
        data['plastic_strain'].fill(0)
    elif case == 'projection':
        gradient[:] = [np.eye(3), np.diag([1, -1, -1]), np.diag([-1, 1, -1])]
        weight[:] = [[2, 1, 1], [4, 3, 3], [3, 4, 3]]
        weight[::2, 0] = [1, 1, 0]
    elif case == 'material':
        data['source_material'][:] = [2**25, 2**25 + 1, 5]
        data['target_material'][:] = [2**25, 2**25, 5]
        data['target_material'][1, 1] = -1
        data['source_material'][2, 2] = -1
    elif case == 'weight':
        weight[:4, 0, 1] = [-1, np.nan, np.inf, -np.inf]
        weight[4, 0] = 0
        weight[5, 0] = [3e38, 3e38, 1e38]
        weight[6, 0] = [1e-28, 2e-28, 0]
    elif case == 'history':
        gradient[:3, 1] = [np.diag([1, 1, scale]) for scale in (-1, 0, 1e-8)]
        gradient[3, 1, 0, 1] = np.inf
        data['plastic_strain'][4, 1, 0, 1] = 1
        data['plastic_strain'][5, 1, 0, 0] = 1
        data['equivalent_plastic_strain'][6, 1] = -1
    elif case == 'parameters':
        data['reference_volume'][:3, 0] = [0, -1, np.nan]
        data['lame_lambda'][3:5, 0] = [-2, np.inf]
        data['shear_modulus'][5:, 0] = [-1, np.nan]
    elif case == 'stencil':
        data['neighbor_valid'][:, 0] = False
        data['weight_gradient'][:, 1] = 0
        data['node_index'][:, :2] = -1
        data['node_index'][:, 2] = 2
    elif case == 'rectangular':
        for name in device.BINDING.reads[4:]:
            data[name] = data[name][:, :2]
        axis = np.asarray([1., -2., 3.]) / np.sqrt(14.)
        rotation = 2 * np.outer(axis, axis) - np.eye(3)
        gradient[:] = rotation @ gradient
    elif case in ('mixed', 'reordered'):
        weight[:, 0, 1] = np.arange(count) / 16
        data['source_material'][::4, 1] = 6
        data['plastic_strain'][1::4, 1, 1, 2] = np.nan
        data['neighbor_valid'][2::4, 1, 0] = False
        gradient[3::4, 1] = np.diag([1, 1, 1e-5])
        if case == 'reordered':
            order = np.random.default_rng(91).permutation(count)
            for name in device.BINDING.reads:
                data[name] = data[name][order]
            for name in device.BINDING.reads[:4]:
                data[name] = data[name][:, [2, 0, 1]]
            data['target_weight'] = data['target_weight'][:, :, [2, 0, 1]]
    return data


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.mpm.material.mpm_history_remap import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    result = device.build(nsource=3, ntarget=3, nneighbor=3, nnode=4)
    assert 0 < result.sbuf_peak <= CAPACITY
    assert result.instructions['DMA'] == 20
    return result


def kernel_check(data, kernel, launch):
    from neuron_sim.mpm.material.mpm_history_remap import kernel as device

    expected = mpm_history_remap(**data)
    count = len(expected.valid)
    if data['target_weight'].shape[1] != kernel.shapes[4][2]:
        kernel = device.build(nsource=3, ntarget=2, nneighbor=3, nnode=4)
    peaks = {}
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        outputs = launch(kernel, batch, args)
        indices = np.arange(128) + batch * 128
        indices[indices >= count] = 0
        for name, actual, reference in zip(expected._fields, outputs, expected, strict=True):
            wanted = reference[indices]
            actual = actual.reshape(wanted.shape)
            if name == 'valid':
                np.testing.assert_array_equal(actual, wanted.astype(np.int32), strict=True)
                continue
            assert actual.dtype == np.float32
            if name == 'slot_force':
                inactive = ~data['neighbor_valid'] | ~np.any(data['weight_gradient'], axis=-1)
                np.testing.assert_array_equal(actual[inactive[indices]], 0)
            if name == 'grid_force':
                np.testing.assert_array_equal(actual[:, 3], 0)
            if name != 'grid_force':
                np.testing.assert_array_equal(actual[~expected.valid[indices]], 0)
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(wanted.astype(float)))
            error = abs(actual.astype(float) - wanted) / bound
            peaks[name] = max(peaks.get(name, 0), error.max())
            assert np.all(error <= 1), (name, error.max(), np.unravel_index(error.argmax(), error.shape))
    assert peaks


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(kernel, case):
    kernel_check(inputs(case), kernel, lambda leaf, batch, args: leaf.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(kernel, case, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    def launch(leaf, batch, args):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, results = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert instruction_counts(folder)['TENSOR_TENSOR'] > 0
        return results

    kernel_check(inputs(case), kernel, launch)


@pytest.mark.simulator
def test_nki_tensor_entry():
    from neuron_sim.mpm.material.mpm_history_remap import kernel as device

    data = kernel_scene(7)
    data['reference_volume'] = .5
    data['node_index'][0, 1, 2] = -1
    with pytest.raises(IndexError, match='active node'):
        device.run(**data)
    data['neighbor_valid'][0, 1, 2] = False
    result = device.run(**data)
    assert result.valid.all()
    np.testing.assert_array_equal(result.slot_force[0, 1, 2], 0)
