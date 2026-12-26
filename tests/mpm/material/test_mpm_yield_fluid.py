"""Compare all yield-fluid ports on the frontend and on a single replayed trn2 program."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_yield_fluid.reference import mpm_yield_fluid
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def affine(dtype, flow):
    gradient = np.vstack((-np.ones(3), np.eye(3))).astype(dtype)
    velocity = np.vstack((np.zeros(3), np.transpose(flow))).astype(dtype)
    return dict(grid_velocity=velocity[None], node_index=np.arange(4).reshape(1, 1, 4),
                weight_gradient=gradient[None, None], volume=0.5, yield_stress=10,
                plastic_viscosity=2, regularization=4, heat_capacity=2,
                temperature=np.array([[16]], dtype), dt=0.25, particle_valid=np.ones((1, 1), bool),
                neighbor_valid=np.ones((1, 1, 4), bool))


def reference_check(actual, expected, scale=None):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    if scale is None:
        scale = abs(reference)
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = np.max(abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize('speed,threshold', [(3, 10), (-3, 10), (2**-12, 10), (2**12, 10), (3, 0), (-4, 0)])
def test_simple_shear(dtype, speed, threshold):
    flow = np.zeros((3, 3), dtype)
    flow[0, 1] = speed
    data = affine(dtype, flow)
    data['yield_stress'] = threshold
    result = mpm_yield_fluid(**data)
    viscosity = 2 + threshold / math.sqrt(speed**2 + 16)
    traction = viscosity * speed
    power = traction * speed / 2
    stress = np.array([[0, traction, 0], [traction, 0, 0], [0, 0, 0]])
    force = np.array([[1, 1, 0], [0, -1, 0], [-1, 0, 0], [0, 0, 0]]) * (traction / 2)
    expected = (flow, (flow + flow.T) / 2, abs(speed), viscosity, stress, power,
                power / 4, force, power / 4, 16 + power / 8)
    ratios = []
    for name, actual, value in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype
        reference = np.array([value] if name == 'grid_force' else [[value]])
        ratios.append(reference_check(actual, reference))
    assert result.dissipated_work.item() > 0
    assert result.stress[0, 0, 0, 1] * speed > 0


@pytest.mark.parametrize('flow', [np.zeros((3, 3)), [[0, -2, 3], [2, 0, 1], [-3, -1, 0]], 3 * np.eye(3)],
                         ids=['rest', 'rotation', 'dilation'])
def test_no_shear(dtype, flow):
    data = affine(dtype, flow)
    result = mpm_yield_fluid(**data)
    np.testing.assert_array_equal(result.velocity_gradient, np.array([[flow]], dtype), strict=True)
    np.testing.assert_array_equal(result.effective_viscosity, 4.5)
    for field in (result.deviatoric_rate, result.shear_rate, result.stress, result.grid_force,
                  result.dissipation_power, result.dissipated_work, result.particle_heat):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, data['temperature'], strict=True)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_tensor_ledger(dtype, count):
    rng = np.random.default_rng(53)
    shape = (count, 3)
    nodes = np.broadcast_to([2, 0, 3, 1, 2], (*shape, 5))
    slopes = rng.integers(-4, 5, (*shape, 5, 3)).astype(dtype) / 8
    slopes[..., 0, :] = -slopes[..., 1:, :].sum(axis=-2)
    velocity = rng.integers(-8, 9, (count, 4, 3)).astype(dtype) / 4
    volume = np.array([0.25, 0.5, 1], dtype)
    threshold = rng.integers(1, 8, shape).astype(dtype) / 4
    plastic = np.array([0, 0.5, 1], dtype)
    epsilon = np.array([1, 0.25, 0.5], dtype)
    capacity = np.array([2, 4, 8], dtype)
    old = rng.integers(1, 32, shape).astype(dtype)
    step = (1 + np.arange(count, dtype=dtype) % 5) / 16
    result = mpm_yield_fluid(velocity, nodes, slopes, volume, threshold, plastic, epsilon,
                             capacity, old.copy(), step, np.ones(shape, bool), np.ones(nodes.shape, bool))

    mapping = np.eye(4)[nodes]
    dense = mapping.swapaxes(-2, -1) @ slopes.astype(float)
    flow = velocity.astype(float)[:, None].swapaxes(-1, -2) @ dense
    diagonal = np.diagonal(flow, axis1=-2, axis2=-1)
    normal = diagonal - diagonal.mean(axis=-1, keepdims=True)
    rows, cols = [0, 1, 2], [1, 2, 0]
    engineering = flow[..., rows, cols] + flow[..., cols, rows]
    shear = np.sqrt(2 * (normal**2).sum(axis=-1) + (engineering**2).sum(axis=-1))
    viscosity = plastic + threshold / np.sqrt(shear**2 + epsilon**2)
    rate = np.zeros_like(flow)
    rate[..., rows, rows] = normal
    rate[..., rows, cols] = rate[..., cols, rows] = engineering / 2
    stress = rate * viscosity[..., None, None] * 2
    power = volume * np.trace(stress @ flow.swapaxes(-1, -2), axis1=-2, axis2=-1)
    work = power * step[:, None]
    contributions = -(slopes.astype(float) @ stress) * volume[:, None, None]
    force = (mapping.swapaxes(-1, -2) @ contributions).sum(axis=1)
    magnitude = (mapping.swapaxes(-1, -2) @ abs(contributions)).sum(axis=1)
    temperature = old + work / capacity
    expected = (flow, rate, shear, viscosity, stress, power, work, force, work, temperature)
    ratios = []
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype
        ratios.append(reference_check(actual, reference, magnitude if name == 'grid_force' else None))
    grid_power = (velocity * result.grid_force).sum(axis=(1, 2))
    ratios.append(reference_check(grid_power, -power.sum(axis=1), (abs(velocity) * magnitude).sum(axis=(1, 2))))
    stored = capacity * (result.temperature - old)
    ratios.append(reference_check(stored, work, capacity * (abs(temperature) + abs(old))))


@pytest.mark.parametrize('field', ['heat_capacity', 'dt', 'volume'])
def test_zero_limits(dtype, field):
    data = affine(dtype, [[0, 3, 0], [0, 0, 0], [0, 0, 0]])
    data[field] = 0
    with np.errstate(all='raise'):
        result = mpm_yield_fluid(**data)
    assert result.stress[0, 0, 0, 1] == 12
    assert result.dissipation_power.item() == (0 if field == 'volume' else 18)
    assert result.dissipated_work.item() == (4.5 if field == 'heat_capacity' else 0)
    assert result.particle_heat.item() == 0
    np.testing.assert_array_equal(result.temperature, data['temperature'], strict=True)
    assert result.grid_force[0, 2, 0] == (0 if field == 'volume' else -6)


def test_two_steps_negative_grid_work(dtype):
    data = affine(dtype, [[0, -3, 0], [0, 0, 0], [0, 0, 0]])
    for expected in (18.25, 20.5):
        result = mpm_yield_fluid(**data)
        grid_work = (result.grid_force * data['grid_velocity']).sum() * data['dt']
        assert grid_work == -4.5
        assert result.particle_heat.item() == -grid_work
        assert data['temperature'].item() == expected - 2.25
        assert result.temperature.item() == expected
        data['temperature'] = result.temperature


def test_empty_stencil(dtype):
    data = affine(dtype, np.eye(3))
    data.update(grid_velocity=np.empty((1, 0, 3), dtype), node_index=np.empty((1, 1, 0), int),
                weight_gradient=np.empty((1, 1, 0, 3), dtype), neighbor_valid=np.empty((1, 1, 0), bool))
    result = mpm_yield_fluid(**data)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.grid_force, data['grid_velocity'], strict=True)
    np.testing.assert_array_equal(result.temperature, data['temperature'], strict=True)


def test_masked_stencil(dtype):
    data = affine(dtype, np.eye(3))
    data.update(node_index=np.array([[[1, -1, 99], [-1, 99, 99], [-1, 99, 99]]]),
                weight_gradient=np.full((1, 3, 3, 3), np.nan, dtype),
                particle_valid=np.array([[True, False, True]]),
                neighbor_valid=np.array([[[True, False, True], [True] * 3, [False] * 3]]),
                regularization=[4, np.nan, 0], temperature=np.array([[1, 2, 3]], dtype))
    data['weight_gradient'][0, 0, 0] = [0, 3, 0]
    data['weight_gradient'][0, 0, 2] = 0
    result = mpm_yield_fluid(**data)
    np.testing.assert_array_equal(result.temperature, np.array([[3.25, 2, 3]], dtype), strict=True)
    for field in (*result[:7], result.particle_heat):
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.grid_force[0, 1], [-18, 0, 0])
    data['neighbor_valid'][0, 0, 1] = True
    with pytest.raises(IndexError):
        mpm_yield_fluid(**data)


@pytest.mark.parametrize('field,value', [('yield_stress', -1), ('plastic_viscosity', np.inf),
                                         ('regularization', 0), ('heat_capacity', -1), ('dt', -1)])
def test_invalid_input(field, value):
    data = affine(np.float64, np.eye(3))
    data[field] = value
    with pytest.raises(ValueError):
        mpm_yield_fluid(**data)


def frame(case, count):
    shape = count, 3
    env = np.arange(count, dtype=np.float32)
    velocity = np.zeros((count, 4, 3), np.float32)
    index = np.tile(np.array([0, 1, 2, 3, -8], np.int32), (*shape, 1))
    gradient = np.tile(np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], np.float32),
                       (*shape, 1, 1))
    particles = np.ones(shape, bool)
    neighbors = np.ones(index.shape, bool)
    volume = np.tile(np.array([.25, .5, 1], np.float32), (count, 1))
    threshold = 1 + volume + (env[:, None] % 7) / 4
    plastic = volume.copy()
    epsilon = volume / 2
    capacity = 4 * volume
    temperature = 10 + volume + env[:, None] / 16
    step = (1 + env % 5) / 32
    if case == 'rotation':
        velocity[:, 1:] = [[0, 2, -3], [-2, 0, 1], [3, -1, 0]]
    elif case == 'dilation':
        velocity[:, 1:] = 3 * np.eye(3)
        velocity[::2, 1:] = .1 * np.eye(3)
        epsilon[:] = 1.e-5
    elif case == 'mixed':
        rng = np.random.default_rng(153)
        velocity[:] = rng.normal(size=velocity.shape)
        index[:] = rng.integers(0, 4, index.shape)
        gradient[:] = rng.uniform(-1, 1, gradient.shape)
        neighbors[:] = rng.random(index.shape) > .15
        particles[:] = rng.random(shape) > .1
        threshold[:] = rng.uniform(0, 3, shape)
        capacity[:] = rng.uniform(.1, 5, shape)
        step[::9] = 0
    elif case != 'rest':
        velocity[:, 2, 0] = (1 + env / 128) * (1 / 1024 if case == 'low' else -16)
        if case == 'masked':
            particles[:, 1] = False
            neighbors[:, 2] = False
            gradient[:, 1:] = np.nan
            index[:, 1:] = -100
            volume[:, 1:] = threshold[:, 1:] = epsilon[:, 1:] = capacity[:, 1:] = plastic[:, 1:] = np.nan
            temperature[:, 1] = -0.
        elif case == 'zero_capacity':
            capacity[:, ::2] = 0
            temperature[:, 0] = -0.
        elif case == 'newtonian':
            threshold[:] = 0
            plastic[:] = 2
        elif case == 'unsupported':
            gradient[:] = 0
            index[:] = -9
            velocity[:] = np.nan
            epsilon[:] = 0
    return SimpleNamespace(nenv=count, grid_velocity=velocity, node_index=index, weight_gradient=gradient,
                           volume=volume, yield_stress=threshold, plastic_viscosity=plastic, regularization=epsilon,
                           heat_capacity=capacity, temperature=temperature, dt=step, particle_valid=particles,
                           neighbor_valid=neighbors)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def program(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.mpm.material.mpm_yield_fluid.kernel import build
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    leaf = build(nnode=4, nparticle=3, nneighbor=5)
    assert 0 < leaf.sbuf_peak <= CAPACITY
    if request.param == 'nki':
        def simulate(*args):
            with simulator_only():
                return leaf.simulate_batch(*args)

        return leaf, simulate

    folder = tmp_path_factory.mktemp('yield_fluid')
    from tests.support import compiled
    compiler = compiled.namespace()
    ports = next(leaf.batches(frame('mixed', 128)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](leaf.function, *ports, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0 and len(outputs) == len(leaf.writes)
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    assert report['instructions']['DMA'] == leaf.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{num}-birsim.npy' for num in range(len(leaf.writes))]

    def replay(*args):
        for name, array in zip(leaf.reads, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, stdout=subprocess.DEVNULL)
        return tuple(np.load(path) for path in paths)

    return leaf, replay


def check(program, data):
    from neuron_sim.mpm.material.mpm_yield_fluid.kernel import BINDING

    leaf, launch = program
    expected = mpm_yield_fluid(*(getattr(data, name) for name in leaf.reads))
    assert expected._fields == BINDING.writes
    batches = [launch(*ports) for ports in leaf.batches(data)]
    batch_size = 128 * leaf.G
    assert len(batches) == (data.nenv + batch_size - 1) // batch_size
    active = data.particle_valid[..., None] & data.neighbor_valid & np.any(data.weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    direction = data.weight_gradient[env, particle, slot]
    traction = (expected.stress[env, particle] @ direction[..., None])[..., 0]
    force_scale = np.zeros(expected.grid_force.shape, np.float64)
    np.add.at(force_scale, (env, data.node_index[env, particle, slot]),
              np.abs(data.volume[env, particle, None] * traction))
    actual = {}
    worst = (0., '', 0)
    for name, chunks, target in zip(leaf.writes, zip(*batches, strict=True), expected, strict=True):
        width = 3 if name == 'grid_force' else 9 if target.ndim == 4 else 1
        assert all(chunk.shape == (128, leaf.G, target.shape[1], width) for chunk in chunks)
        values = np.concatenate(chunks).reshape(-1, *target.shape[1:])
        assert values.dtype == target.dtype == np.float32
        padding = values[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(values[0], padding.shape))
        result = values[:data.nenv]
        actual[name] = result
        scale = force_scale if name == 'grid_force' else np.abs(target.astype(np.float64))
        ratio = np.abs(result.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio.max()), name, int(location[0])))
        assert ratio.max() <= 1, (name, location, ratio.max(), result[location], target[location])
        if name != 'grid_force':
            unchanged = expected.particle_heat == 0 if name == 'temperature' else ~active.any(axis=-1)
            np.testing.assert_array_equal(result[unchanged].view(np.uint32), target[unchanged].view(np.uint32))
    return SimpleNamespace(**actual)


@pytest.mark.parametrize('case,count', [('rest', 1), ('rotation', 7), ('dilation', 7), ('low', 7), ('high', 129),
                                        ('masked', 7), ('zero_capacity', 129), ('unsupported', 7),
                                        ('mixed', 129), ('mixed', 2048)])
def test_response(program, case, count):
    result = check(program, frame(case, count))
    if case in ('rest', 'rotation', 'dilation', 'unsupported'):
        for field in (result.shear_rate, result.stress, result.grid_force,
                      result.dissipated_work, result.particle_heat):
            np.testing.assert_array_equal(field, 0.)
    if case == 'zero_capacity':
        assert np.all(result.dissipated_work > 0)
        np.testing.assert_array_equal(result.particle_heat[:, ::2], 0.)
        assert np.all(result.particle_heat[:, 1] > 0)


def test_diagonal_extension(program):
    data = frame('rest', 7)
    data.grid_velocity[:, 1:] = np.diag([4., -2., 1.])
    data.grid_velocity[:, 1:] += np.arange(7)[:, None, None] * np.eye(3)
    result = check(program, data)
    expected = np.broadcast_to(np.diag([3., -3., 0.]), result.deviatoric_rate.shape)
    np.testing.assert_array_equal(result.deviatoric_rate, expected)


def test_rebind(program):
    data = frame('newtonian', 7)
    first = check(program, data)
    np.testing.assert_array_equal(first.effective_viscosity, 2.)
    data.temperature = first.temperature
    data.yield_stress[:] = 3
    data.regularization[:] = .125
    second = check(program, data)
    assert np.all(second.effective_viscosity > first.effective_viscosity)
    assert np.all(second.temperature > first.temperature)
    data.grid_velocity *= -1
    third = check(program, data)
    np.testing.assert_array_equal(third.grid_force, -second.grid_force)
    np.testing.assert_array_equal(third.particle_heat, second.particle_heat)
