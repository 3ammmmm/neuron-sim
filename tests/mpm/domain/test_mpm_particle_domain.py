"""Independent physical-space quadrature and patch tests for finite boxes.

The kernel cases exercise the same finite-box program with changing support on both simulators.
"""

import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_particle_domain import reference as mpm_particle_domain
from neuron_sim.mpm.domain.mpm_particle_domain.reference import run as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, centers, widths, batch=1):
    shape = (8, 5, 4)
    origin = np.array([-2, 1, 3], dtype)
    spacing = np.array([0.5, 2, 1], dtype)
    size = (batch, len(centers))
    position = np.broadcast_to(np.array(centers, dtype), (*size, 3)).copy() * spacing + origin
    half_width = np.broadcast_to(np.array(widths, dtype), position.shape).copy() * spacing
    mass = np.broadcast_to(np.arange(1, len(centers) + 1, dtype=dtype), size).copy()
    velocity = mass[..., None] * np.array([2, -1, 3], dtype)
    stress = np.broadcast_to(np.array([[1, 2, -1], [2, -3, 0], [-1, 0, 4]], dtype), (*size, 3, 3)).copy()
    nodes = np.indices(shape, dtype=dtype).reshape(3, -1).T
    speed = np.broadcast_to(nodes**2 - nodes[:, [2, 0, 1]], (batch, len(nodes), 3)).copy()
    return dict(position=position, half_width=half_width, mass=mass, velocity=velocity, volume=mass / 2,
                stress=stress, valid=np.ones(size, bool), origin=origin, spacing=spacing, grid_shape=shape,
                grid_velocity=speed)


def _check(actual, expected):
    assert actual.shape == expected.shape
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual.dtype == np.float32
        error = np.abs(actual.astype(float) - expected)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert np.all(ratio <= 1)


def _quadrature(center, radius, nodes, step):
    low, high = max(nodes[0], center - radius), min(nodes[-1], center + radius)
    cuts = [low, *nodes[(nodes > low) & (nodes < high)], high]
    weight = np.zeros_like(nodes)
    gradient = np.zeros_like(nodes)
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        for offset in (0.25, 0.75):
            point = start + offset * (end - start)
            delta = (point - nodes) / step
            scale = (end - start) / (2 * (high - low))
            weight += scale * np.maximum(0, 1 - abs(delta))
            gradient -= scale * np.sign(delta) * (abs(delta) < 1) / step
    return weight, gradient


def _reference(data):
    shape = data['grid_shape']
    grid = np.zeros((np.prod(shape), 7))
    stencils = []
    for particle, center in enumerate(data['position'][0].astype(float)):
        radius = data['half_width'][0, particle].astype(float)
        axes = []
        for axis, count in enumerate(shape):
            step = float(data['spacing'][axis])
            nodes = data['origin'][axis] + step * np.arange(count)
            axes.append(_quadrature(center[axis], radius[axis], nodes, step))
        weight = np.zeros(len(grid))
        gradient = np.zeros((len(grid), 3))
        for node, coord in enumerate(product(*map(range, shape))):
            for component in range(4):
                value = np.prod([axes[axis][int(component == axis)][index] for axis, index in enumerate(coord)])
                if component == 3:
                    weight[node] = value
                else:
                    gradient[node, component] = value
        amount = weight * data['mass'][0, particle]
        grid[:, 0] += amount
        grid[:, 1:4] += amount[:, None] * data['velocity'][0, particle]
        grid[:, 4:] -= data['volume'][0, particle] * gradient @ data['stress'][0, particle].T
        stencils.append((weight, gradient))
    return stencils, grid


@pytest.mark.parametrize('irregular', [False, True])
def test_piecewise_integrals_shared_nodes(irregular):
    precision = np.float32 if irregular else np.float64
    data = _case(precision, [[3, 1.75, 1.5], [-0.25, 3.75, 2.5], [2.25, 2, 1]],
                 [[2, 0.5, 1], [0.75, 0.75, 1.5], [1, 2, 0.25]])
    if irregular:
        data['half_width'] *= np.float32(1.137)
    result = mpm_particle_domain.run(**data)
    stencils, grid = _reference(data)
    for particle, (weight, gradient) in enumerate(stencils):
        mask = result.neighbor_valid[0, particle]
        nodes = np.flatnonzero(weight > 0)
        np.testing.assert_array_equal(result.node_index[0, particle, mask], nodes)
        _check(result.weight[0, particle, mask], weight[nodes])
        _check(result.weight_gradient[0, particle, mask], gradient[nodes])
        _check(result.particle_velocity_new[0, particle], weight @ data['grid_velocity'][0])
        _check(result.velocity_gradient[0, particle], data['grid_velocity'][0].T @ gradient)
    _check(result.grid_mass[0], grid[:, 0])
    _check(result.grid_momentum[0], grid[:, 1:4])
    _check(result.grid_force[0], grid[:, 4:])
    missing = ~result.neighbor_valid
    assert missing.any()
    np.testing.assert_array_equal(result.node_index[missing], -1)
    np.testing.assert_array_equal(result.weight[missing], 0)
    np.testing.assert_array_equal(result.weight_gradient[missing], 0)


@pytest.mark.parametrize('center,width', [([3, 2, 1.5], [2, 1, 0.5]), ([0, 4, 2.5], [1, 2, 1.5]),
                                         ([2, 1.25, 3], [0, 0, 0]), ([7, 0, 2], [0, 0.5, 0])])
def test_affine_reconstruction(dtype, center, width):
    data = _case(dtype, [center], width)
    matrix = np.array([[2, 3, 0], [-1, 4, 1], [1, -2, 3]], dtype)
    points = data['origin'] + np.indices(data['grid_shape']).reshape(3, -1).T * data['spacing']
    data['grid_velocity'][0] = points @ matrix.T + 2
    result = mpm_particle_domain.run(**data)
    low = np.maximum(data['position'] - data['half_width'], points.min(axis=0))
    high = np.minimum(data['position'] + data['half_width'], points.max(axis=0))
    np.testing.assert_array_equal(result.particle_velocity_new, (low + high) / 2 @ matrix.T + 2)
    np.testing.assert_array_equal(result.velocity_gradient[0, 0], matrix)
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)
    np.testing.assert_array_equal(result.grid_mass.sum(axis=1), 1)
    np.testing.assert_array_equal(result.grid_momentum.sum(axis=1), data['velocity'][:, 0])
    power = (result.grid_force * data['grid_velocity']).sum()
    np.testing.assert_array_equal(power, -0.5 * (data['stress'] * matrix).sum())


def test_far_nodes_not_point_or_fixed_stencil(dtype):
    data = _case(dtype, [[3, 2, 1]], [3, 0, 0])
    data['grid_velocity'].fill(0)
    data['grid_velocity'][0, 9] = 12
    result = mpm_particle_domain.run(**data)
    np.testing.assert_array_equal(result.grid_mass.reshape(data['grid_shape'])[:, 2, 1] * 12, [1, 2, 2, 2, 2, 2, 1, 0])
    np.testing.assert_array_equal(result.particle_velocity_new, 1)
    np.testing.assert_array_equal(result.velocity_gradient[0, 0, :, 0], -4)
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)


def test_zero_width_symmetric_limit(dtype):
    data = _case(dtype, [[2, 1.5, 1.25]], 0)
    point = mpm_particle_domain.run(**data)
    data['half_width'][..., 0] = 2**-12
    narrow = mpm_particle_domain.run(**data)
    assert np.count_nonzero(point.grid_mass) == 4
    assert point.neighbor_valid.sum() == 12
    np.testing.assert_array_equal(point.grid_force.reshape(*data['grid_shape'], 3).sum(axis=(1, 2))[1], [0.5, 1, -0.5])
    np.testing.assert_array_equal(narrow.velocity_gradient[..., 0], point.velocity_gradient[..., 0])
    np.testing.assert_array_equal(narrow.grid_mass.reshape(data['grid_shape'])[1].sum(), 2**-13)


def test_translation_and_crossing(dtype):
    data = _case(dtype, [[1.75, 2, 1]], [0.5, 0.25, 0.5])
    first = mpm_particle_domain.run(**data)
    shift = np.array([4, -7, 8], dtype)
    data['position'] += shift
    data['origin'] += shift
    moved = mpm_particle_domain.run(**data)
    for before, after in zip(first, moved, strict=True):
        np.testing.assert_array_equal(before, after)
    data['position'][..., 0] += 1
    crossed = mpm_particle_domain.run(**data)
    np.testing.assert_array_equal(crossed.node_index, first.node_index + 40)
    np.testing.assert_array_equal(crossed.weight, first.weight)


def test_129_environments(dtype):
    data = _case(dtype, [[3.25, 2, 1], [3.25, 2, 1]], [1, 1, 0.5], 129)
    factor = np.arange(1, 130, dtype=dtype)
    data['mass'] *= factor[:, None]
    data['grid_velocity'] += factor[:, None, None]
    data['stress'] *= factor[:, None, None, None]
    result = mpm_particle_domain.run(**data)
    np.testing.assert_array_equal(result.grid_mass.sum(axis=1), 3 * factor)
    np.testing.assert_array_equal(result.grid_momentum.sum(axis=1), factor[:, None] * [10, -5, 15])
    mean_y_squared = (1 + 2 * 4 + 9) / 4
    np.testing.assert_array_equal(result.particle_velocity_new[:, 1, 1], mean_y_squared - 3.25 + factor)
    np.testing.assert_array_equal(result.grid_force, result.grid_force[:1] * factor[:, None, None])


def test_disjoint_touch_and_disabled(dtype):
    data = _case(dtype, [[-1, 2, 2], [9, 2, 2], [1, 2, 2], [2, 2, 2]], 1)
    data['mass'][0, 2] = 0
    data['valid'][0, 3] = False
    data['position'][0, 3] = np.nan
    result = mpm_particle_domain.run(**data)
    assert result.node_index.shape == (1, 4, 0)
    for field in result[4:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('field,value', [('half_width', -1), ('half_width', np.nan), ('spacing', 0),
                                         ('grid_shape', (1, 5, 4)), ('grid_shape', (8, 5, 5))])
def test_bad_geometry(field, value):
    data = _case(np.float32, [[3, 2, 1]], 1)
    if field == 'half_width':
        data[field][0, 0, 1] = value
    else:
        data[field] = value
    with pytest.raises(ValueError):
        mpm_particle_domain.run(**data)


CASES = [('cross', 1), ('knots', 5), ('clipped', 7), ('shared', 3), ('empty', 2), ('wide', 9),
         ('conserve', 1), ('random', 129)]


def _scene(case, size):
    from neuron_sim.mpm.domain.mpm_particle_domain import kernel as domain

    MODEL = domain.Grid(3, (-1., 2., .25), (.5, 2., 1.), (4, 3, 3))
    rng = np.random.default_rng(152 + size)
    shape = (size, MODEL.nparticle)
    center = np.empty((*shape, 3), np.float32)
    center[:] = [[1.25, .875, .5], [2.25, 1.5, .25], [.5, .5, .75]]
    radius = np.empty_like(center)
    radius[:] = [[.75, .25, .125], [.5, .75, .5], [.125, .25, .5]]
    valid = np.ones(shape, bool)
    mass = rng.uniform(.25, 2., shape).astype(np.float32)
    if case == 'knots':
        center[:] = [[1, 1, 0], [3, 2, 2], [2, .25, .75]]
        radius.fill(0.)
    elif case == 'clipped':
        center[:] = [[-.25, 2.25, .5], [3.5, 1., .5], [1.5, 1., -.125]]
        radius[:] = [[.5, .75, .5], [.5, .25, 0.], [1., 0., .25]]
    elif case == 'shared':
        center[:] = [1.5, .75, .5]
        radius[:] = [.75, .625, .375]
        mass[1, 1] = -1
        valid[2, 0] = False
        center[2, 0] = radius[2, 0] = np.nan
    elif case == 'empty':
        center[:, 0, 0] = -.75
        mass[:, 1] = 0.
        valid[:, 2] = False
    elif case == 'wide':
        radius[:, 0] = [5., 4., 2.]
        radius[:, 1] = [0., .1137, 2**-12]
        radius[:, 2] = [1.375, 0., .875]
    elif case == 'conserve':
        center[:] = [1.5, 1., 1.]
        radius[:] = [.5, .75, .5]
        mass[:] = [1., 2., 3.]
    elif case == 'random':
        center[:] = rng.uniform(-.5, [3.5, 2.5, 2.5], center.shape)
        radius[:] = rng.uniform(0., 1.25, radius.shape)
        valid[:] = rng.random(shape) > .15
        center[-1, 0] = [1., 1., .5]
        radius[-1, 0] = 0.
        valid[-1, 0] = True
    origin = np.asarray(MODEL.origin, np.float32)
    spacing = np.asarray(MODEL.spacing, np.float32)
    stress = rng.uniform(-1., 1., (*shape, 3, 3)).astype(np.float32)
    stress[~valid] = np.nan
    velocity = rng.uniform(-1., 1., center.shape).astype(np.float32)
    volume = rng.uniform(.25, 1., shape).astype(np.float32)
    grid = rng.uniform(-1., 1., (size, np.prod(MODEL.grid_shape), 3)).astype(np.float32)
    if case == 'conserve':
        velocity[:] = [[1, 2, 0], [0, 1, -1], [1, 0, 2]]
        volume.fill(.5)
        stress[:] = np.eye(3)
        grid[:] = origin + np.indices(MODEL.grid_shape).reshape(3, -1).T * spacing
    return dict(position=origin + center * spacing, half_width=radius * spacing, mass=mass, valid=valid,
                velocity=velocity, stress=stress, volume=volume, origin=origin, spacing=spacing,
                grid_shape=MODEL.grid_shape, grid_velocity=grid)


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    initial = next(program.batches(SimpleNamespace(nenv=1, **_scene('cross', 1))))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA'] == 17
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(first))]

    def replay(*args):
        for name, tile in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', tile)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        '--act-root-json', package / 'pwp/pwp_bin_trainium/act_info.json',
                        '--dve-root-json', package / 'dve/dve_bin_gen3/dve_info.json'],
                       cwd=work, check=True, timeout=60)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*initial), first, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.mpm.domain.mpm_particle_domain import kernel as domain
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    MODEL = domain.Grid(3, (-1., 2., .25), (.5, 2., 1.), (4, 3, 3))
    program = domain.build(MODEL)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        launch = _compiled(program, tmp_path_factory.mktemp('domain'))
    else:
        def launch(*args):
            with _testing.simulator_only():
                return program.simulate_batch(*args)

    def run(data):
        size, particles = data['mass'].shape
        batches = [launch(*args) for args in program.batches(SimpleNamespace(nenv=size, **data))]
        assert len(batches) == (size + 127) // 128
        for batch in batches:
            for index, field in enumerate(batch):
                assert field.dtype == (np.int32 if index < 2 else np.float32)
            assert np.isin(batch[1], (0, 1)).all()
            np.testing.assert_array_equal(batch[0][batch[1] == 0], -1)
            np.testing.assert_array_equal(batch[2][batch[1] == 0], 0.)
            np.testing.assert_array_equal(batch[3].reshape(*batch[1].shape, 3)[batch[1] == 0], 0.)
        return domain.unpack(batches, size, particles, data['grid_velocity'].shape[1])

    return run


def _compare(actual, expected):
    assert actual._fields == expected._fields
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(value, target, strict=True, err_msg=name)
            continue
        error = np.abs(value.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target.astype(np.float64)) + 1))
        assert np.all(ratio <= 1), name
    inactive = ~expected.neighbor_valid.any(axis=2)
    for field in actual[-2:]:
        np.testing.assert_array_equal(field[inactive], 0.)
    if not expected.neighbor_valid.any():
        for field in actual[4:]:
            np.testing.assert_array_equal(field, 0.)


@pytest.mark.parametrize(('case', 'size'), CASES)
def test_transfer(execute, case, size):
    from neuron_sim.mpm.domain.mpm_particle_domain import kernel as domain

    MODEL = domain.Grid(3, (-1., 2., .25), (.5, 2., 1.), (4, 3, 3))
    data = _scene(case, size)
    result = execute(data)
    expected = reference(**data)
    _compare(result, expected)
    if case == 'knots':
        assert np.any(result.neighbor_valid & (result.weight == 0))
        np.testing.assert_array_equal(result.weight, expected.weight)
    if case == 'wide':
        np.testing.assert_array_equal(result.node_index[0, 0], np.arange(np.prod(MODEL.grid_shape)))
    if case == 'conserve':
        np.testing.assert_array_equal(result.grid_mass.sum(), 6.)
        np.testing.assert_array_equal(result.grid_momentum.sum(axis=1), [[4., 4., 4.]])
        np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0.)
        np.testing.assert_array_equal(result.particle_velocity_new, data['position'])
        np.testing.assert_array_equal(result.velocity_gradient, data['stress'])
        np.testing.assert_array_equal((result.grid_force * data['grid_velocity']).sum(), -4.5)


@pytest.mark.simulator
def test_nki_public_entry():
    from neuron_sim.mpm.domain.mpm_particle_domain import kernel as domain
    from tests.support import kernel_contract_checks as _testing

    data = _scene('cross', 3)
    data['spacing'] = .5
    data['grid_shape'] = (2, 3, 4)
    data['grid_velocity'] = data['grid_velocity'][:, :24]
    data['position'][:] = data['origin'] + [.25, .5, .75]
    with _testing.simulator_only():
        actual = domain.run(**data)
    _compare(actual, reference(**data))
