"""Independent particle-by-sample sums and material-point trajectories.

Check both physical execution paths against the complete frame.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.deformable.sph_cloth_coupling.reference import sph_cloth_coupling
from neuron_sim.coupling.deformable.sph_cloth_coupling.reference import sph_cloth_coupling as numpy_ref
from tests.support import compiled as compile_support

STATES = ('pos', 'vel', 'node_pos', 'node_vel')


def reference_scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        pos=batch([[.25, .5, .25], [.75, .75, -.125], [3, 0, 0]]),
        vel=batch([[.1, 0, -.2], [0, -.3, 0], [0, .5, 0]]), mass=batch([1, .75, 2]),
        valid=batch([True, True, True], bool), fluid_density=batch([2, 1.5, 2]),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]]),
        node_vel=batch([[0, .25, 0], [.5, 0, 0], [0, .2, 0], [0, -.25, .5]]),
        node_mass=batch([1, .5, 2, 1]), fixed=batch([False] * 4, bool),
        triangles=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1, 0]),
        barycentric=np.array([[.5, .25, .25], [.25, .25, .5], [.125, .125, .75]], dtype),
        surface_density=.5, smoothing_length=1., reference_density=2.,
        pressure_coefficient=.5, viscosity=.125, dt=.0625,
    )


def reference(data):
    inputs = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
              for key, value in data.items()}
    result = {key: inputs[key].copy() for key in STATES}
    count, particles, _ = inputs['pos'].shape
    faces = inputs['sample_face']
    for key in ('sample_pos', 'sample_vel', 'sample_reaction'):
        result[key] = np.zeros((count, len(faces), 3))
    result['sample_area'] = np.zeros((count, len(faces)))
    for key in ('density_increment', 'density', 'pressure'):
        result[key] = np.zeros((count, particles))
    for key in ('pressure_force', 'viscosity_force', 'force'):
        result[key] = np.zeros_like(result['pos'])
    for key in ('node_force', 'fixed_reaction'):
        result[key] = np.zeros_like(result['node_pos'])
    mass = inputs['mass']
    result['bad_mass'] = inputs['valid'] & ~((mass > 0) & np.isfinite(mass))
    radius = inputs['smoothing_length']
    poly = 315 / (64 * math.pi * radius**9)
    for env in range(count):
        step = np.broadcast_to(inputs['dt'], (count,))[env]
        fixed = inputs['fixed'][env]
        for sample, face in enumerate(faces):
            nodes = inputs['triangles'][face]
            first, second, third = inputs['node_pos'][env, nodes]
            left, right = second - first, third - first
            area = math.sqrt((left @ left) * (right @ right) - (left @ right)**2) / 2
            result['sample_area'][env, sample] = area / list(faces).count(face)
            for node, weight in zip(nodes, inputs['barycentric'][sample], strict=True):
                result['sample_pos'][env, sample] += weight * inputs['node_pos'][env, node]
                if not fixed[node]:
                    result['sample_vel'][env, sample] += weight * inputs['node_vel'][env, node]
        for particle in range(particles):
            index = env, particle
            if not inputs['valid'][index] or result['bad_mass'][index]:
                continue
            neighbors = []
            for sample, point in enumerate(result['sample_pos'][env]):
                offset = inputs['pos'][index] - point
                distance = math.hypot(*offset)
                if distance >= radius:
                    continue
                boundary_mass = inputs['surface_density'] * result['sample_area'][env, sample]
                gap = radius**2 - distance**2
                result['density_increment'][index] += boundary_mass * poly * gap**3
                neighbors.append((sample, offset, distance, gap, boundary_mass))
            density = inputs['fluid_density'][index] + result['density_increment'][index]
            pressure = inputs['pressure_coefficient'] * (density - inputs['reference_density'])
            result['density'][index] = density
            result['pressure'][index] = pressure
            for sample, offset, distance, gap, boundary_mass in neighbors:
                volume = mass[index] * boundary_mass / density**2
                normal = 12 * volume * pressure * poly * gap**2 * offset
                laplace = 45 * (radius - distance) / (math.pi * radius**6)
                relative = result['sample_vel'][env, sample] - inputs['vel'][index]
                drag = inputs['viscosity'] * volume * laplace * relative
                result['pressure_force'][index] += normal
                result['viscosity_force'][index] += drag
                result['force'][index] += normal + drag
                result['sample_reaction'][env, sample] -= normal + drag
                for corner, node in enumerate(inputs['triangles'][faces[sample]]):
                    result['node_force'][env, node] -= inputs['barycentric'][sample, corner] * (normal + drag)
            result['vel'][index] += step * result['force'][index] / mass[index]
            result['pos'][index] += step * result['vel'][index]
        for node, pinned in enumerate(fixed):
            index = env, node
            if pinned:
                result['fixed_reaction'][index] = -result['node_force'][index]
                result['node_vel'][index] = 0
            else:
                result['node_vel'][index] += step * result['node_force'][index] / inputs['node_mass'][index]
                result['node_pos'][index] += step * result['node_vel'][index]
    return result


def check(data, expected=None):
    if expected is None:
        expected = reference(data)
    actual = sph_cloth_coupling(**data)
    dtype = data['pos'].dtype
    assert actual.keys() == expected.keys()
    maximum = 0.
    for key, target in expected.items():
        value = actual[key]
        assert value.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == dtype
        ratio = np.abs(value.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert np.all(ratio <= 1), (key, ratio.max())
        maximum = max(maximum, ratio.max(initial=0))
    pinned = data['fixed']
    np.testing.assert_array_equal(actual['node_pos'][pinned], data['node_pos'][pinned])
    np.testing.assert_array_equal(actual['node_vel'][pinned], 0)
    np.testing.assert_array_equal(actual['fixed_reaction'][~pinned], 0)
    inactive = ~data['valid'] | expected['bad_mass']
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(actual[key][inactive], data[key][inactive])
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_shared_nodes_and_signed_pressure(dtype):
    result = check(reference_scene(dtype))
    assert result['pressure'][0, 0] > 0 > result['pressure'][0, 1]
    assert np.all(np.linalg.norm(result['sample_reaction'], axis=-1) > 0)
    np.testing.assert_array_equal(result['force'][0, 2], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_deforming_trajectory(dtype):
    data = reference_scene(dtype)
    baseline = data.copy()
    for frame in range(4):
        expected = reference(baseline)
        result = check(data, expected)
        if frame:
            assert result['sample_area'][0, 0] > .25
        for key in STATES:
            data[key] = result[key]
            baseline[key] = expected[key]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_translation(dtype):
    data = reference_scene(dtype)
    data['node_vel'][:] = data['vel'][:] = [.5, -.25, .125]
    initial = check(data)
    np.testing.assert_array_equal(initial['viscosity_force'], 0)
    for key in ('pos', 'node_pos'):
        data[key] += [4, -2, 1]
    shifted = check(data)
    np.testing.assert_array_equal(shifted['force'], initial['force'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exit_and_reentry(dtype):
    data = reference_scene(dtype)
    data['node_vel'][:] = [0, 0, 4]
    data['dt'] = .5
    first = check(data)
    assert first['density_increment'].any()
    data.update({key: first[key] for key in STATES})
    out = check(data)
    for key in ('density_increment', 'pressure_force', 'viscosity_force', 'sample_reaction', 'node_force'):
        np.testing.assert_array_equal(out[key], 0)
    data.update({key: out[key] for key in STATES})
    data['node_vel'] *= -2
    back = check(data)
    data.update({key: back[key] for key in STATES})
    assert check(data)['density_increment'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_cloth(dtype):
    data = reference_scene(dtype)
    data['fixed'][:] = True
    data['node_mass'][:] = 0
    result = check(data)
    np.testing.assert_array_equal(result['sample_vel'], 0)
    np.testing.assert_array_equal(result['fixed_reaction'], -result['node_force'])
    assert result['fixed_reaction'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_environment_isolation(dtype):
    data = reference_scene(dtype, 129)
    rng = np.random.default_rng(617)
    data['node_pos'] += rng.uniform(-.1, .1, data['node_pos'].shape)
    data['fixed'][::3, 1] = True
    data['valid'][1::4, 0] = False
    data['mass'][2::5, 1] = np.nan
    data['mass'][-1, 0] = 0
    data['dt'] = np.linspace(0, .1, 129, dtype=dtype)
    data['smoothing_length'] = 1.25
    data['node_vel'][0, 1] = 0
    result = check(data)
    for key in STATES:
        np.testing.assert_array_equal(result[key][0], data[key][0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coincident_and_cutoff(dtype):
    data = reference_scene(dtype)
    data['sample_face'] = np.array([0])
    data['barycentric'] = np.array([[1, 0, 0]], dtype)
    data['pos'][0, :2] = [[0, 0, 0], [0, 0, 1]]
    result = check(data)
    np.testing.assert_array_equal(result['pressure_force'], 0)
    assert result['viscosity_force'][0, 0].any()
    np.testing.assert_array_equal(result['density_increment'][0, 1:], 0)
    np.testing.assert_array_equal(result['node_force'][0, 1:], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [True, False])
def test_no_active_area(dtype, empty):
    data = reference_scene(dtype)
    if empty:
        data['sample_face'] = np.empty(0, int)
        data['barycentric'] = np.empty((0, 3), dtype)
    else:
        data['node_pos'][:] = 0
    result = check(data)
    for key in ('sample_area', 'force', 'node_force', 'density_increment'):
        np.testing.assert_array_equal(result[key], 0)


LIMIT = 16 * np.finfo(np.float32).eps


def kernel_scene(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(
        pos=batch([[.25, .375, .25], [.75, .625, -.125], [2.5, .5, .25]]),
        vel=batch([[.2, 0, -.1], [0, -.25, .1], [.125, .25, 0]]),
        mass=batch([1., .75, 1.25]), fluid_density=batch([2.25, 1., 2.]), valid=batch([True] * 3, bool),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .375]]),
        node_vel=batch([[0, .125, 0], [.5, 0, 0], [0, .25, 0], [0, -.125, .5]]),
        node_mass=batch([1., 1.5, .875, 2.]), fixed=batch([False] * 4, bool),
        triangles=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1, 0]),
        barycentric=np.array([[.5, .25, .25], [.25, .25, .5], [.125, .125, .75]], np.float32),
        surface_density=.5, smoothing_length=1., reference_density=2.,
        pressure_coefficient=.625, viscosity=.125, dt=.0625,
    )


def compare(actual, expected, inputs):
    assert actual.keys() == expected.keys()
    worst = (0., '')
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype == bool:
            assert_array_equal(value, target, strict=True)
            continue
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(value), finite)
        assert_array_equal(value[~finite], target[~finite])
        reference = target[finite].astype(float)
        ratio = np.abs(value[finite] - reference) / (LIMIT * (1 + np.abs(reference)))
        worst = max(worst, (ratio.max(initial=0.), name))
        assert worst[0] <= 1., worst
    fixed = inputs['fixed']
    assert_array_equal(actual['node_pos'][fixed].view('u4'), inputs['node_pos'][fixed].view('u4'))
    assert_array_equal(actual['node_vel'][fixed].view('u4'), 0)
    assert_array_equal(actual['fixed_reaction'][~fixed], 0)
    frozen = ~inputs['valid'] | expected['bad_mass'] | (np.asarray(inputs['dt']).reshape(-1, 1) == 0)
    for name in ('pos', 'vel'):
        assert_array_equal(actual[name][frozen].view('u4'), inputs[name][frozen].view('u4'))
    for name in ('density_increment', 'pressure_force', 'viscosity_force', 'force', 'sample_reaction', 'node_force'):
        silent = np.all(expected[name] == 0, axis=-1) if expected[name].ndim == 3 else expected[name] == 0
        assert_array_equal(actual[name][silent], 0)


def compiled(model, data, folder):
    from neuron_sim.coupling.deformable.sph_cloth_coupling import kernel as coupling
    from neuron_sim.runtime import conv

    compiler = compile_support.namespace()
    leaf = coupling.build(model)
    assert 0 < leaf.sbuf_peak <= conv.CAPACITY
    outputs = {name: [] for name in leaf.output_names}
    for batch, args in enumerate(leaf.batches(data)):
        directory = folder / str(batch)
        directory.mkdir(parents=True)
        path, physical = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(directory),
                                                  simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        log = (directory / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        for name, tile in zip(leaf.output_names, physical, strict=True):
            assert tile.shape == (128, 1, *model.shape(name))
            if name == 'bad_mass':
                assert tile.dtype == np.int32 and np.isin(tile, (0, 1)).all()
            else:
                assert tile.dtype == np.float32
            outputs[name].append(tile)
    result = {}
    for name in leaf.writes:
        field = getattr(data, name)
        if name not in outputs:
            assert field.size == 0
            result[name] = field.copy()
        else:
            result[name] = np.concatenate(outputs[name])[:data.nenv].reshape(field.shape).astype(field.dtype)
    return result


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.sph_cloth_coupling import kernel as coupling
    from neuron_sim.runtime import conv

    launches = []
    simulate = conv.Kernel.simulate_batch

    def record(leaf, *args):
        launches.append((leaf, args))
        return simulate(leaf, *args)

    monkeypatch.setattr(conv.Kernel, 'simulate_batch', record)

    def frame(inputs, previous=None):
        model, data = coupling.prepare(**inputs)
        if request.param == 'level1':
            launches.clear()
            state, info = conv.run_segment(model, data, 'sph_cloth_coupling')
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('sph_cloth_coupling', 'kernel')
            assert len(launches) == (data.nenv + 127) // 128
            assert 0 < info['sbuf_peak'] <= conv.CAPACITY
            for batch, (leaf, args) in enumerate(launches):
                assert info['instructions'] == {key: len(launches) * value for key, value in leaf.instructions.items()}
                assert leaf.reads[:9] == ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'node_pos',
                                          'node_vel', 'node_mass', 'fixed')
                indices = np.arange(batch * 128, (batch + 1) * 128)
                indices[indices >= data.nenv] = 0
                for name, tile in zip(leaf.reads[:9], args[:9], strict=True):
                    assert_array_equal(tile, inputs[name][indices].reshape(tile.shape))
            result = {name: getattr(state, name) for name in coupling.BINDING.writes}
        else:
            result = compiled(model, data, tmp_path / ('first' if previous is None else 'second'))
            assert not launches
        reference = inputs if previous is None else inputs | {key: previous[key] for key in STATES}
        expected = numpy_ref(**reference)
        compare(result, expected, inputs)
        return result, expected

    return frame


@pytest.mark.simulator
def test_kernel_shared_nodes_and_signed_pressure(run):
    result, _ = run(kernel_scene(1))
    assert result['pressure'][0, 0] > 0 > result['pressure'][0, 1]
    assert np.all(np.linalg.norm(result['sample_reaction'], axis=-1) > 0)
    assert np.all(np.linalg.norm(result['node_force'], axis=-1) > 0)
    assert_array_equal(result['force'][0, 2], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('exit_support', [False, True], ids=['deform', 'withdraw'])
def test_frame_readback(run, exit_support):
    inputs = kernel_scene(3)
    if exit_support:
        inputs['node_vel'][:] = [0, 0, 4]
        inputs['dt'] = .5
    first, expected = run(inputs)
    assert first['density_increment'].any()
    inputs.update({name: first[name] for name in STATES})
    second, _ = run(inputs, expected)
    if exit_support:
        for name in ('density_increment', 'pressure_force', 'viscosity_force', 'sample_reaction', 'node_force'):
            assert_array_equal(second[name], 0)
    else:
        for name in ('sample_area', 'sample_pos', 'sample_vel', 'sample_reaction'):
            assert not np.array_equal(second[name], first[name])


@pytest.mark.simulator
def test_viscous_reversal(run):
    inputs = kernel_scene(2)
    inputs['pressure_coefficient'] = 0.
    inputs['vel'][:] = 0
    inputs['node_vel'][0] = [1, 0, 0]
    inputs['node_vel'][1] = [-1, 0, 0]
    result, _ = run(inputs)
    assert result['viscosity_force'][0, 0, 0] > 0 > result['sample_reaction'][0, 0, 0]
    for name in ('viscosity_force', 'sample_reaction', 'node_force'):
        assert_array_equal(result[name][0], -result[name][1])


@pytest.mark.simulator
def test_fixed_and_degenerate(run):
    inputs = kernel_scene(5)
    inputs['node_pos'][1] = 0
    inputs['fixed'][0] = True
    inputs['fixed'][2:, 1] = True
    inputs['node_mass'][inputs['fixed']] = 0.
    result, _ = run(inputs)
    assert_array_equal(result['sample_vel'][0], 0)
    assert_array_equal(result['fixed_reaction'][0], -result['node_force'][0])
    assert result['fixed_reaction'][0].any()
    assert_array_equal(result['sample_reaction'][1], 0)


@pytest.mark.simulator
def test_tail_and_disabled_particles(run):
    inputs = kernel_scene(129)
    rng = np.random.default_rng(110)
    inputs['node_pos'] += rng.uniform(-.1, .1, inputs['node_pos'].shape)
    inputs['dt'] = np.linspace(0, .125, 129, dtype=np.float32)
    inputs['fixed'][::4, 0] = True
    inputs['valid'][2::5, 0] = False
    inputs['mass'][3::7, 1] = np.nan
    inputs['mass'][4::9, 0] = np.inf
    inputs['mass'][-1, 1] = -1
    inputs['smoothing_length'] = 1.25
    result, _ = run(inputs)
    assert result['bad_mass'][-1, 1]
    assert not np.array_equal(result['sample_area'][0], result['sample_area'][-1])


@pytest.mark.simulator
def test_coincidence_and_cutoff(run):
    inputs = kernel_scene(1)
    inputs['sample_face'] = np.array([0])
    inputs['barycentric'] = np.array([[1, 0, 0]], np.float32)
    inputs['pos'][0, :2] = [[0, 0, 0], [0, 0, 1]]
    result, _ = run(inputs)
    assert result['viscosity_force'][0, 0].any()
    assert_array_equal(result['density_increment'][0, 1:], 0)
    assert_array_equal(result['pressure_force'], 0)


@pytest.mark.simulator
def test_no_samples(run):
    inputs = kernel_scene(1)
    inputs['sample_face'] = np.empty(0, int)
    inputs['barycentric'] = np.empty((0, 3), np.float32)
    result, _ = run(inputs)
    assert result['sample_reaction'].shape == (1, 0, 3)
    assert_array_equal(result['node_force'], 0)
