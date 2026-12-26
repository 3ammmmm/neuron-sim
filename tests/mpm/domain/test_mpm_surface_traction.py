"""Compare every surface budget and vector against the reference on both NKI paths.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.mpm.domain.mpm_surface_traction.reference import mpm_surface_traction


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        position=batch([[1, 2, -1], [0, 1, 2], [-1, 0, 1]]),
        reference_area=batch([[0, 0, 1], [1, 0, 0], [0, -.5, 0]]),
        deformation_gradient=batch([np.eye(3)] * 3), pressure=batch([2, -1, 0]),
        traction=batch([[1, -2, 3], [0, 0, 0], [2, 0, -1]]),
        material=batch([1, 0, 1], np.int32), particle_valid=batch([True] * 3, bool),
        node_index=batch([[0, 1, 1], [1, 2, 0], [2, 1, 3]], np.int32),
        weight=batch([[.5, .25, .25], [.25, .5, .25], [.125, .375, .5]]),
        neighbor_valid=batch([[True] * 3] * 3, bool), nnode=5, nmaterial=3,
    )


@pytest.mark.parametrize(('gradient', 'area'), [
    (np.eye(3), [0, 0, 1]),
    ([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [1, 0, 0]),
    (np.diag([2, 3, .25]), [0, 0, 6]),
    (np.diag([-1, 2, 3]), [0, 0, -2]),
    (np.diag([2, 2, 0]), [0, 0, 4]),
], ids=['identity', 'rotation', 'stretch', 'reflection', 'rank_two'])
def test_current_area(dtype, gradient, area):
    data = reference_scene(dtype)
    data['deformation_gradient'][0, 0] = gradient
    result = mpm_surface_traction(**data)
    vector = np.array(area)
    np.testing.assert_array_equal(result.area_vector[0, 0], vector)
    np.testing.assert_array_equal(result.pressure_force[0, 0], -2 * vector)
    tangent = np.where(vector == 0, [1, -2, 3], 0) * abs(vector).sum()
    np.testing.assert_array_equal(result.tangent_force[0, 0], tangent)
    np.testing.assert_array_equal(result.particle_force[0, 0], tangent - 2 * vector)
    np.testing.assert_array_equal(result.particle_torque[0, 0], np.cross([1, 2, -1], tangent - 2 * vector))
    np.testing.assert_array_equal(result.particle_force[0, 1:], [[1, 0, 0], [1, 0, -.5]])


def test_shear_pressure_pair(dtype):
    data = reference_scene(dtype)
    data['deformation_gradient'][:, :, 2, 0] = .5
    data['reference_area'][:] = [0, 0, 1]
    data['pressure'][:] = [2, -2, 0]
    data['traction'][:] = 0
    data['node_index'][:] = 2
    result = mpm_surface_traction(**data)
    np.testing.assert_array_equal(result.area_vector[0, 0], [-.5, 0, 1])
    np.testing.assert_array_equal(result.particle_force[0], [[1, 0, -2], [-1, 0, 2], [0, 0, 0]])
    np.testing.assert_array_equal(result.grid_force, 0)
    np.testing.assert_array_equal(result.grid_torque[0, 2], [-2, -1, -1])
    np.testing.assert_array_equal(result.total_deposit, result.total_load)


def integrate(data, edges):
    count, particles = data['pressure'].shape
    area, pressure, tangent, force, torque = np.zeros((5, count, particles, 3))
    grid = np.zeros((count, data['nnode'], 6))
    applied, received = np.zeros((2, count, data['nmaterial'], 6))
    total, deposit = np.zeros((2, count, 6))
    for env, point in np.ndindex(count, particles):
        key = env, point
        if not data['particle_valid'][key]:
            continue
        stencil = np.zeros(data['nnode'])
        for slot, weight in enumerate(data['weight'][key]):
            if data['neighbor_valid'][key][slot] and weight > 0:
                stencil[data['node_index'][key][slot]] += float(weight)
        if not stencil.any():
            continue
        transform = data['deformation_gradient'][key].astype(float)
        left, right = edges[key].astype(float)
        face = np.cross(transform @ left, transform @ right) / 2
        size = np.linalg.norm(face)
        if not size:
            continue
        area[key] = face
        pressure[key] = -float(data['pressure'][key]) * face
        tangent[key] = np.cross(face, np.cross(data['traction'][key].astype(float), face)) / size
        force[key] = pressure[key] + tangent[key]
        torque[key] = np.cross(data['position'][key].astype(float), force[key])
        load = np.r_[force[key], torque[key]]
        phase = data['material'][key]
        applied[env, phase] += load
        total[env] += load
        for node, fraction in enumerate(stencil):
            grid[env, node] += fraction * load
            received[env, phase] += fraction * load
            deposit[env] += fraction * load
    return area, pressure, tangent, force, torque, grid[..., :3], grid[..., 3:], applied, received, total, deposit


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('deform', [False, True], ids=['rotation', 'mixed'])
def test_triangle_scatter(dtype, count, deform):
    data = reference_scene(dtype, count)
    rng = np.random.default_rng(77)
    quaternion = rng.normal(size=(count, 3, 4))
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    rotation = quat_to_mat(quaternion)
    if deform:
        rotation = rotation @ [[1.5, .25, 0], [0, .75, .5], [-.25, 0, 1]]
        data['neighbor_valid'][:, 1, 2] = False
        data['node_index'][:, 1, 2] = -1
    data['deformation_gradient'][:] = rotation
    edges = rng.integers(-4, 5, size=(count, 3, 2, 3)).astype(dtype) / 4
    data['reference_area'][:] = np.cross(edges[..., 0, :], edges[..., 1, :]) / 2
    for field in ('position', 'pressure', 'traction'):
        data[field][:] = rng.uniform(-1, 1, data[field].shape)
    data['particle_valid'][1::3, 2] = False
    expected = integrate(data, edges)
    result = mpm_surface_traction(**data)
    maximum = 0.
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
        silent = np.all(reference == 0, axis=-1)
        np.testing.assert_array_equal(actual[silent], 0)
        error = np.abs(actual.astype(float) - reference)
        ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
        assert ratio.max() <= 1, (name, ratio.max())
        maximum = max(maximum, ratio.max())


def test_clipped_shared_and_repeated_nodes(dtype):
    data = reference_scene(dtype)
    data['neighbor_valid'][0, 0, 0] = False
    data['node_index'][0, 0, 0] = 99
    data['weight'][0, 1] = [0, .5, -.25]
    edges = np.array([[[[2, 0, 0], [0, 1, 0]], [[0, 2, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]]]])
    expected = integrate(data, edges)
    result = mpm_surface_traction(**data)
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(result.material_deposit[0, 0], result.material_load[0, 0] / 2)
    np.testing.assert_array_equal(result.grid_force[0, 1], [.875, -1, -1.1875])


@pytest.mark.parametrize('case', ['invalid', 'zero_area', 'collapsed', 'no_slots', 'no_weight'])
def test_reference_inactive(dtype, case):
    data = reference_scene(dtype)
    if case == 'invalid':
        data['particle_valid'][:] = False
        data['deformation_gradient'][:] = np.nan
    elif case == 'zero_area':
        data['reference_area'][:] = 0
    elif case == 'collapsed':
        data['deformation_gradient'][:] = np.diag([0, 1, 0])
    elif case == 'no_slots':
        data['neighbor_valid'][:] = False
    else:
        data['weight'][:] = 0
    data['material'][:] = -1
    data['node_index'][:] = -1
    for field in ('position', 'traction', 'pressure'):
        data[field][:] = np.nan
    with np.errstate(all='raise'):
        for output in mpm_surface_traction(**data):
            np.testing.assert_array_equal(output, 0)


@pytest.mark.parametrize(('field', 'index'), [('node_index', -1), ('node_index', 5), ('material', -1), ('material', 3)])
def test_active_bounds(dtype, field, index):
    data = reference_scene(dtype)
    data[field][0, 2] = index
    with pytest.raises(IndexError):
        mpm_surface_traction(**data)


def kernel_scene(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    return dict(
        position=batch([[1, -.5, 0], [.25, 0, 1], [-1, .5, 1], [.5, .25, -.5]]),
        reference_area=batch([[0, 0, 1], [1, 0, 0], [0, -.5, 0], [.25, -.5, .75]]),
        deformation_gradient=batch([np.eye(3)] * 4), pressure=batch([2, -.5, 1, .25]),
        traction=batch([[1, 0, 3], [1, 2, -1], [1, 2, 0], [.5, -.25, 1]]),
        material=batch([0, 1, 0, 1], np.int32), particle_valid=np.ones((count, 4), bool),
        node_index=batch([[0, 1, 1], [1, 2, 3], [3, 0, 1], [1, 1, 1]], np.int32),
        weight=batch([[.5, .25, .25], [.5, .125, .375], [.25, .5, .25], [.5, .25, .25]]),
        neighbor_valid=np.ones((count, 4, 3), bool), nnode=5, nmaterial=3,
    )


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.domain.mpm_surface_traction.kernel import build

    kernel = build(nparticle=4, nneighbor=3, nnode=5, nmaterial=3)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 21
    return kernel


def compare(actual, expected):
    errors = []
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        assert np.isfinite(result).all(), name
        silent = np.all(reference == 0, axis=-1)
        np.testing.assert_array_equal(result[silent], 0, err_msg=name)
        if name in expected._fields[:5]:
            inactive = np.all(expected.area_vector == 0, axis=-1)
            np.testing.assert_array_equal(result[inactive].view(np.uint32), reference[inactive].view(np.uint32))
        target = reference.astype(float)
        ratio = abs(result - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, result[worst], reference[worst], ratio[worst])
        errors.append((ratio[worst], name, worst[0]))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, program, tmp_path, monkeypatch):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    def check(data, frame=0):
        count = len(data['position'])
        expected = mpm_surface_traction(**data)
        assert program.writes == expected._fields
        batches = []
        for batch, args in enumerate(program.batches(SimpleNamespace(nenv=count, **data))):
            if request.param == 'nki':
                with simulator_only():
                    outputs = program.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        actual = []
        for parts, reference in zip(zip(*batches, strict=True), expected, strict=True):
            values = np.concatenate(parts).reshape(-1, *reference.shape[1:])
            np.testing.assert_array_equal(values[count:], np.broadcast_to(values[0], values[count:].shape))
            actual.append(values[:count])
        compare(actual, expected)
        return type(expected)(*actual)

    return check


def test_stretch(run):
    data = kernel_scene(1)
    data['deformation_gradient'][:] = np.diag([2, 3, .5])
    result = run(data)
    np.testing.assert_array_equal(result.area_vector[0, 0], [0, 0, 6])
    np.testing.assert_array_equal(result.pressure_force[0, 0], [0, 0, -12])


def test_rotated_shear(run):
    data = kernel_scene(7)
    data['deformation_gradient'][:] = [[0, -1, .5], [1, .25, 0], [0, .5, 1]]
    data['deformation_gradient'][1::2, :, :, 0] *= -1
    run(data)


def test_shared_clipped(run):
    data = kernel_scene(1)
    data['neighbor_valid'][0, 0, 0] = False
    data['node_index'][0, 0, 0] = -1
    data['weight'][0, 1] = [0, .5, -.25]
    result = run(data)
    assert np.any(result.total_load != result.total_deposit)
    fourth_z = np.sqrt(.875) * (1 - .75 / .875) - .25 * .75
    error = abs(float(result.grid_force[0, 1, 2]) - (fourth_z - 1))
    assert error <= 16 * np.finfo(np.float32).eps * (2 + abs(fourth_z))


def test_withdraw(run):
    data = kernel_scene(7)
    before = run(data)
    assert np.any(before.total_deposit)
    data['pressure'][:] = data['traction'][:] = 0
    after = run(data, 1)
    np.testing.assert_array_equal(before.area_vector, after.area_vector)
    for field in after[1:]:
        np.testing.assert_array_equal(field, 0)


def test_kernel_inactive(run):
    data = kernel_scene(7)
    data['particle_valid'][:, 0] = False
    data['neighbor_valid'][:, 1] = False
    data['weight'][:, 2] = [-1, 0, -2]
    data['deformation_gradient'][:, :3] = np.nan
    data['reference_area'][:, 3] = 0
    data['node_index'][:] = data['material'][:] = -1
    for name in ('position', 'traction', 'pressure'):
        data[name][:] = np.nan
    for field in run(data):
        np.testing.assert_array_equal(field.view(np.uint32), 0)


def test_singular(run):
    data = kernel_scene(1)
    data['deformation_gradient'][:] = np.diag([-1, 2, 0])
    data['traction'][:, 1:3] = np.nan
    result = run(data)
    np.testing.assert_array_equal(result.area_vector[0, 0], [0, 0, -2])
    np.testing.assert_array_equal(result.particle_force[0, 1:3], 0)


def test_area_range(run):
    data = kernel_scene(7)
    data['reference_area'][:, 0, 2] = 2.**-80
    data['reference_area'][:, 1, 0] = 2.**72
    data['traction'][:, 1, 0] = 0
    result = run(data)
    assert result.tangent_force[0, 0, 0] > 0


def random_scene(count):
    data = kernel_scene(count)
    rng = np.random.default_rng(177)
    for name in ('reference_area', 'position', 'traction', 'pressure'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    gradient = data['deformation_gradient']
    gradient += rng.uniform(-.5, .5, gradient.shape)
    data['particle_valid'][::3, 0] = False
    data['neighbor_valid'][1::2, 2, 0] = False
    data['material'][:] = rng.integers(3, size=data['material'].shape)
    data['node_index'][:] = rng.integers(5, size=data['node_index'].shape)
    data['weight'][:] = rng.uniform(-.125, .625, data['weight'].shape)
    return data


def test_tail_batch(run):
    run(random_scene(129))
