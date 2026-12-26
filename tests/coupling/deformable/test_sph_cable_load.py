"""Run the same material table on changing frames at both NKI levels.

Closed-form checks for moving cable quadrature and two-way loads.
"""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cable_load import reference as numpy_ref
from neuron_sim.coupling.deformable.sph_cable_load.static import BINDING, STAGES, Samples
from neuron_sim.coupling.deformable.sph_cable_load import reference as sph_cable_load

BOUND = 16 * np.finfo(np.float32).eps
TABLE = Samples([[0, 1], [1, 2]], [[0, .25, 1], [0, .5, 1]], [[.125, .21], [.16, .08]])
PARAMS = dict(smoothing_length=1.5, reference_density=2., pressure_coefficient=3., viscosity=.75)
CASES = ('shared', 'reverse', 'moving', 'stretch', 'bend', 'collapse', 'point', 'distant', 'fixed',
         'massless', 'bad_node', 'bad_particle', 'edge_off', 'one_interval', 'disabled', 'no_fluid',
         'coflow', 'coincident', 'cutoff', 'compression', 'translated', 'tail')


def _frame(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    frame = dict(pos=batch([[.25, .25, .125], [1.5, .25, 0], [2, .75, .5]]),
                 vel=batch([[1, .25, 0], [-.5, 1, .5], [0, .5, -.25]]), mass=batch([1, .5, 2]),
                 fluid_density=batch([2, 1.75, 2.25]), valid=batch([True] * 3, bool),
                 position=batch([[0, 0, 0], [2, 0, 0], [2, .75, 1]]),
                 velocity=batch([[0, 1, 0], [1, -1, .5], [.25, .5, -.5]]), inv_mass=batch([1, .5, 1]),
                 node_valid=batch([True] * 3, bool), edge_valid=batch([True] * 2, bool),
                 sample_valid=batch([[True] * 2] * 2, bool), fixed=batch([False] * 3, bool))
    if count == 1:
        return frame
    rng = np.random.default_rng(167 + count)
    frame['vel'] += rng.uniform(-.25, .25, frame['vel'].shape).astype(np.float32)
    frame['position'][:, 2] += rng.uniform(-.2, .2, (count, 3)).astype(np.float32)
    for index in range(count):
        case = CASES[index % len(CASES)] if index != 128 else 'tail'
        row = {name: value[index] for name, value in frame.items()}
        if case == 'reverse':
            row['vel'] *= -1
        elif case == 'moving':
            row['velocity'] += [1, -2, 3]
        elif case == 'stretch':
            row['position'][1] *= 1.75
        elif case == 'bend':
            row['position'][1] = [.3, .7, -.6]
        elif case == 'collapse':
            row['position'][1] = row['position'][0]
        elif case == 'point':
            row['position'][:] = 1
        elif case == 'distant':
            row['pos'] += 10
        elif case == 'fixed':
            row['fixed'][1] = True
        elif case == 'massless':
            row['inv_mass'][::2] = 0
        elif case == 'bad_node':
            row['node_valid'][0] = False
            row['position'][0] = np.nan
            row['velocity'][0] = np.inf
        elif case == 'bad_particle':
            row['valid'][1] = False
            for name in ('pos', 'vel', 'mass', 'fluid_density'):
                row[name][1] = np.nan
        elif case == 'edge_off':
            row['edge_valid'][1] = False
        elif case == 'one_interval':
            row['sample_valid'][:] = [[False, True], [False, False]]
        elif case == 'disabled':
            row['sample_valid'][:] = False
        elif case == 'no_fluid':
            row['valid'][:] = False
        elif case == 'coflow':
            row['vel'][:] = row['velocity'][:] = [.5, -.25, 1]
        elif case == 'coincident':
            row['pos'][0] = [.25, 0, 0]
        elif case == 'cutoff':
            row['sample_valid'][:] = [[True, False], [False, False]]
            row['pos'][:] = [.25, 1.5, 0]
        elif case == 'compression':
            row['fluid_density'] *= 1.6
        elif case == 'translated':
            row['pos'] -= [2, 5, 7]
            row['position'] -= [2, 5, 7]
        elif case == 'tail':
            row['velocity'] *= -3
            row['fixed'][:] = True
            row['position'][2] = [-1, -.5, 1]
    return frame


def _execute(level, kernel, data, folder):
    import nki

    with patch.object(numpy_ref, 'run', side_effect=AssertionError('host fallback')):
        if level == 'nki':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                result = kernel.simulate(data)
                assert simulate.call_count == (data.nenv + 127) // 128
                return result
        from tests.support import compiled

        batches = []
        for index, inputs in enumerate(kernel.batches(data)):
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, values = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(path),
                                                 simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            batches.append(values)
        outputs = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            target = getattr(data, name)
            raw = np.concatenate(parts)
            assert raw.dtype == (np.int32 if name == 'active' else np.float32)
            if name == 'active':
                assert np.isin(raw, (0, 1)).all()
            outputs[name] = raw[:data.nenv].reshape(target.shape).astype(target.dtype)
        return data.replace(**outputs)


def _check(result, reference, indices):
    peak = (0., '', 0)
    for name in BINDING.writes:
        actual = getattr(result, name)[indices]
        expected = getattr(reference, name)[indices]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        if name == 'active':
            np.testing.assert_array_equal(actual, expected)
            continue
        assert actual.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        ref = expected.astype(float)
        ratio = abs(actual.astype(float) - ref) / (BOUND * (1 + abs(ref)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        peak = max(peak, (float(ratio[worst]), name, int(indices[worst[0]])))
        assert peak[0] <= 1, peak
        if name in ('density_increment', 'sample_force', 'node_force', 'reaction', 'particle_force'):
            silent = (expected == 0).all(-1) if expected.ndim > 2 else expected == 0
            np.testing.assert_array_equal(actual[silent].view(np.uint32), expected[silent].view(np.uint32))
    particle = result.particle_force[indices].astype(float)
    nodes = result.node_force[indices].astype(float)
    terms = abs(reference.particle_force[indices].astype(float)).sum(1)
    terms += abs(reference.node_force[indices].astype(float)).sum(1)
    assert (abs(particle.sum(1) + nodes.sum(1)) <= BOUND * (1 + terms)).all()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def program(request):
    from neuron_sim.coupling.deformable.sph_cable_load import kernel as load

    kernel = load.build(TABLE, 3, 3, **PARAMS)
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    assert load.BINDING is numpy_ref.BINDING is BINDING
    return request.param, kernel


@pytest.fixture(scope='module')
def mixed(program, tmp_path_factory):
    from neuron_sim.coupling.deformable.sph_cable_load import kernel as load

    frame = _frame(129)
    data = load.prepare(TABLE, **frame)
    result = _execute(*program, data, tmp_path_factory.mktemp('mixed'))
    return result, numpy_ref.run(TABLE, **frame, **PARAMS)


@pytest.mark.parametrize('case', CASES)
def test_mixed(mixed, case):
    result, reference = mixed
    indices = np.arange(CASES.index(case), 128, len(CASES))
    if case == 'tail':
        indices = np.append(indices, 128)
    _check(result, reference, indices)
    if case in ('point', 'distant', 'cutoff', 'disabled', 'no_fluid'):
        for name in ('density_increment', 'particle_force', 'node_force', 'sample_force'):
            np.testing.assert_array_equal(getattr(result, name)[indices], 0.)
    if case == 'coflow':
        np.testing.assert_array_equal(result.viscosity_force[indices], 0.)
    if case == 'shared':
        assert np.all(np.linalg.norm(reference.sample_force[indices].sum(2), axis=-1) > 0)
    if case in ('fixed', 'massless', 'tail'):
        assert np.any(result.reaction[indices])


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7])
def test_rebind(program, count, tmp_path):
    from neuron_sim.coupling.deformable.sph_cable_load import kernel as load

    frame = _frame(count)
    frame['vel'] *= -2
    frame['velocity'][:, 1] += [.75, -.25, .5]
    frame['position'][:, 2] += [.75, -.25, .5]
    result = _execute(*program, load.prepare(TABLE, **frame), tmp_path)
    _check(result, numpy_ref.run(TABLE, **frame, **PARAMS), np.arange(count))


@pytest.mark.parametrize('fault', ['missing_endpoint', 'cross_environment'])
def test_detect_fault(mixed, fault):
    result, reference = mixed
    force = result.node_force.copy()
    if fault == 'missing_endpoint':
        force[:, 1] -= (reference.sample_force[:, 0] * TABLE.fraction[0, :, None]).sum(1)
    else:
        force[128] = force[0]
    with pytest.raises(AssertionError, match='node_force'):
        _check(result.replace(node_force=force), reference, np.array([0, 128]))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_single_contact(level, tmp_path):
    from neuron_sim.coupling.deformable.sph_cable_load import kernel as load

    samples = Samples([[0, 1]], [0, .5, 1], .125)
    frame = dict(pos=np.array([[[.5, 0, 0]]], np.float32), vel=[[[0, 1, 0]]], mass=[[1]],
                 fluid_density=[[2]], valid=True, position=[[[0, 0, 0], [2, 0, 0]]], velocity=[[[0]*3]*2],
                 inv_mass=[[1, 0]], sample_valid=[[[True, False]]])
    params = dict(smoothing_length=1., reference_density=2., pressure_coefficient=3., viscosity=1.)
    kernel = load.build(samples, 1, 2, **params)
    result = _execute(level, kernel, load.prepare(samples, **frame), tmp_path)
    _check(result, numpy_ref.run(samples, **frame, **params), np.array([0]))
    mass = 2 * np.pi * .125**2
    density = 2 + mass * 315 / (64 * np.pi)
    drag = mass * 45 / (np.pi * density**2)
    np.testing.assert_array_equal(result.pressure_force, 0.)
    np.testing.assert_allclose(result.particle_force, [[[0, -drag, 0]]], atol=BOUND, rtol=BOUND)
    np.testing.assert_allclose(result.node_force[0, :, 1], [.75 * drag, .25 * drag], atol=BOUND, rtol=BOUND)
    np.testing.assert_array_equal(result.reaction[:, 1], -result.node_force[:, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['particles', 'edges', 'neither'])
def test_nki_entry(empty):
    from neuron_sim.coupling.deformable.sph_cable_load import kernel as load

    frame = _frame(1)
    samples = TABLE
    if empty == 'particles':
        for name in BINDING.reads[:5]:
            frame[name] = frame[name][:, :0]
    if empty == 'edges':
        samples = Samples(TABLE.edges[:0], [0, .5, 1], .1)
        for name in ('edge_valid', 'sample_valid'):
            frame[name] = frame[name][:, :0]
    expected = numpy_ref.run(samples, **frame, **PARAMS)
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('host fallback')):
        actual = load.run(samples, **frame, **PARAMS)
    assert actual._fields == expected._fields
    for value, ref in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, ref, atol=BOUND, rtol=BOUND, strict=True)


EDGES = [[0, 1], [1, 2]]
CUTS = [[0, .25, 1], [0, .5, 1]]
RADII = [[.125, .25], [.125, .0625]]
PRECISIONS = pytest.mark.parametrize('dtype', [np.float64, np.float32])


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        pos=batch([[.5, .25, 0], [1.75, .25, .125], [2, .5, .75]]),
        vel=batch([[1, 0, -.5], [-1, 1, 0], [0, .25, .75]]), mass=batch([1, .5, 2]),
        fluid_density=batch([2, 1.75, 1.5]), valid=batch([True]*3, bool),
        position=batch([[0, 0, 0], [2, 0, 0], [2, .75, 1]]),
        velocity=batch([[0, 1, 0], [1, -1, .5], [.25, .5, -.5]]), inv_mass=batch([1, .5, 0]),
        node_valid=batch([True]*3, bool), edge_valid=batch([True]*2, bool),
        sample_valid=batch([[True]*2]*2, bool), fixed=batch([True, False, False], bool),
        smoothing_length=2., reference_density=2., pressure_coefficient=3., viscosity=.75,
    )


def reference(data):
    """Integrate each interval separately, completing each particle's density before forces."""
    count = len(data['pos'])
    shape = (count, 2, 2)
    active = np.zeros(shape, bool)
    point, speed, tangent, load = (np.zeros((*shape, 3)) for _ in range(4))
    length_weight, boundary_mass = (np.zeros(shape) for _ in range(2))
    increment, density, pressure = (np.zeros((count, 3)) for _ in range(3))
    normal, viscous, node, reaction = (np.zeros((count, 3, 3)) for _ in range(4))
    support = data['smoothing_length']
    rho0 = data['reference_density']
    scale = (315 / (64 * np.pi)) / support**3
    for env in range(count):
        intervals = []
        for edge, (start, end) in enumerate(EDGES):
            if not data['edge_valid'][env, edge] or not data['node_valid'][env, [start, end]].all():
                continue
            coords = data['position'][env]
            velocities = data['velocity'][env]
            length = np.linalg.norm(coords[end] - coords[start])
            if length == 0:
                continue
            for slot, radius in enumerate(RADII[edge]):
                index = env, edge, slot
                if not data['sample_valid'][index]:
                    continue
                lower, upper = CUTS[edge][slot:slot+2]
                fraction = (lower + upper) / 2
                active[index] = True
                point[index] = (1 - fraction)*coords[start] + fraction*coords[end]
                speed[index] = (1 - fraction)*velocities[start] + fraction*velocities[end]
                tangent[index] = (coords[end] - coords[start]) / length
                length_weight[index] = (upper - lower)*length
                boundary_mass[index] = rho0*np.pi*radius**2*length_weight[index]
                intervals.append((index, fraction))

        for particle in np.flatnonzero(data['valid'][env]):
            fluid = env, particle
            neighbors = []
            for index, _ in intervals:
                offset = data['pos'][fluid] - point[index]
                square = sum(value*value for value in offset)
                if square < support**2:
                    factor = 1 - square/support**2
                    increment[fluid] += boundary_mass[index]*(scale*(factor*factor*factor))
                    neighbors.append((index, offset, factor, np.sqrt(square)))
            rho = data['fluid_density'][fluid] + increment[fluid]
            density[fluid] = rho
            pressure[fluid] = data['pressure_coefficient']*(rho - rho0)
            mass = data['mass'][fluid]
            for index, offset, factor, distance in neighbors:
                gradient = (-6*scale/support**2*factor*factor)*offset
                push = -mass*boundary_mass[index]*(2*pressure[fluid]/(rho*rho))*gradient
                laplace = (45/np.pi)/support**6*(support - distance)
                drag = data['viscosity']*((mass/rho)*(boundary_mass[index]/rho))*laplace
                shear = drag*(speed[index] - data['vel'][fluid])
                normal[fluid] += push
                viscous[fluid] += shear
                load[index] -= push + shear
        for edge, (start, end) in enumerate(EDGES):
            contributions = [(load[index], fraction) for index, fraction in intervals if index[1] == edge]
            node[env, start] += sum((1 - fraction)*force for force, fraction in contributions)
            node[env, end] += sum(fraction*force for force, fraction in contributions)
        held = data['fixed'][env] | (data['inv_mass'][env] == 0)
        reaction[env, held] = -node[env, held]
    return (active, point, speed, tangent, length_weight, boundary_mass, increment, density, pressure,
            normal, viscous, normal + viscous, load, node, reaction)


def compare(actual, expected):
    assert actual.shape == expected.shape
    if actual.dtype != np.float32:
        np.testing.assert_array_equal(actual, expected)
        return 0.
    np.testing.assert_array_equal(actual[expected == 0], 0)
    ratio = np.abs(actual.astype(float) - expected) / (16*np.finfo(np.float32).eps*(1 + np.abs(expected)))
    assert ratio.max() <= 1
    return ratio.max()


def check(data):
    result = sph_cable_load.run(Samples(EDGES, CUTS, RADII), **data)
    double = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
              for key, value in data.items()}
    expected = reference(double)
    maximum = 0.
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == (bool if target.dtype == bool else data['pos'].dtype)
        maximum = max(maximum, compare(actual, target))
    terms = np.concatenate((result.particle_force, result.node_force + result.reaction, -result.reaction), axis=1)
    budget = np.abs(expected[11]).sum(axis=1) + np.abs(expected[13]).sum(axis=1)
    residual = np.abs(terms.astype(float).sum(axis=1))
    ratio = residual / (16*np.finfo(terms.dtype).eps*(1 + budget))
    assert ratio.max() <= 1
    return result


def test_binding_and_partition():
    assert BINDING is sph_cable_load.BINDING and STAGES == ()
    assert BINDING.segment == 'sph_cable_load'
    assert BINDING.reads == tuple(inspect.signature(sph_cable_load.run).parameters)[1:13]
    assert BINDING.writes == sph_cable_load.CableLoad._fields
    cuts = np.array(CUTS)
    samples = Samples(EDGES, cuts, RADII)
    cuts.fill(0)
    np.testing.assert_array_equal(samples.fraction, [[.125, .625], [.25, .75]])
    np.testing.assert_array_equal(samples.weight, [[.25, .75], [.5, .5]])
    for field in (samples.edges, samples.fraction, samples.weight, samples.radius):
        assert not field.flags.writeable


@PRECISIONS
@pytest.mark.parametrize('motion', ['comoving', 'axial', 'transverse', 'pressure'])
def test_single_segment(dtype, motion):
    data = scene(dtype)
    data['valid'][:, 1:] = False
    data['edge_valid'][:, 1] = False
    data['sample_valid'][:, 0, 0] = False
    data['velocity'][:] = [1, 2, 3]
    data['vel'][:] = [1, 2, 3]
    if motion == 'axial':
        data['vel'][:, 0, 0] += 1
    if motion == 'transverse':
        data['vel'][:, 0, 1] += 1
    if motion != 'pressure':
        data['pressure_coefficient'] = 0.
    result = check(data)
    force = result.particle_force[0, 0]
    if motion == 'comoving':
        np.testing.assert_array_equal(force, 0)
    elif motion == 'pressure':
        assert force[0] < 0 < force[1]
    else:
        assert force[0 if motion == 'axial' else 1] < 0
    np.testing.assert_array_equal(result.node_force[0, 0], -.375*force)
    np.testing.assert_array_equal(result.node_force[0, 1], -.625*force)
    np.testing.assert_array_equal(result.reaction[0, 0], -result.node_force[0, 0])


@PRECISIONS
def test_coincident_pair_once(dtype):
    samples = Samples([[0, 1]], [0, .25, .625, 1], .125)
    result = sph_cable_load.run(
        samples, np.array([[[3.5, 0, 0]]], dtype=dtype), [[[0, 1, 0]]], [[1]], [[2]], True,
        [[[0, 0, 0], [8, 0, 0]]], [[[0, 0, 0], [0, 0, 0]]], [[1, 0]],
        smoothing_length=1, reference_density=2, pressure_coefficient=3, viscosity=1,
    )
    mass = 2*np.pi*.125**2*3
    rho = 2 + mass*(315/(64*np.pi))
    drag = ((1/rho)*(mass/rho))*(45/np.pi)
    np.testing.assert_array_equal(result.pressure_force, 0)
    np.testing.assert_array_equal(result.length_weight, [[[2, 3, 3]]])
    compare(result.density, np.array([[rho]]))
    compare(result.particle_force, np.array([[[0, -drag, 0]]]))
    compare(result.node_force, np.array([[[0, 9/16*drag, 0], [0, 7/16*drag, 0]]]))
    for wrong_mass in (mass/3, 2*mass):
        with pytest.raises(AssertionError):
            compare(result.density, np.array([[2 + wrong_mass*(315/(64*np.pi))]]))


@PRECISIONS
def test_distributed_load(dtype):
    data = scene(dtype)
    result = check(data)
    np.testing.assert_array_equal(result.length_weight.sum(axis=2), [[2, 1.25]])
    assert np.all(np.linalg.norm(result.sample_force, axis=-1) > 0)
    assert np.any(result.reaction[0, 2])
    np.testing.assert_array_equal(result.reaction[0, 1], 0)
    data['position'][0, 1] = [1, 0, 0]
    data['position'][0, 2] = [1, .75, 1]
    data['velocity'][0, 1] *= -1
    moved = check(data)
    np.testing.assert_array_equal(moved.boundary_mass[:, 0], .5*result.boundary_mass[:, 0])


@PRECISIONS
@pytest.mark.parametrize('mode', ['collapsed', 'node', 'edge', 'particle', 'sample', 'outside'])
def test_dynamic_masks(dtype, mode):
    data = scene(dtype)
    if mode == 'collapsed':
        data['position'][0, 0] = data['position'][0, 1]
    elif mode == 'node':
        data['node_valid'][0, 0] = False
        data['position'][0, 0] = np.nan
        data['velocity'][0, 0] = np.inf
    elif mode == 'edge':
        data['edge_valid'][0, 0] = False
    elif mode == 'particle':
        data['valid'][0, 1] = False
        for name in ('pos', 'vel', 'mass', 'fluid_density'):
            data[name][0, 1] = np.nan
    elif mode == 'sample':
        data['sample_valid'][0, :, 1] = False
    else:
        data['pos'] += 8
    with np.errstate(all='raise'):
        check(data)


@PRECISIONS
@pytest.mark.parametrize('count', [7, 129])
def test_mixed_environments(dtype, count):
    data = scene(dtype, count)
    rows = np.arange(count)
    data['pos'][:, :, 1] += (rows[:, None] % 13)/32
    data['velocity'][:, 1, 2] -= rows/128
    data['node_valid'][1::7, 2] = False
    data['position'][2::7, 1] = 0
    data['fixed'][3::7, 1] = True
    data['edge_valid'][4::7, 0] = False
    data['sample_valid'][5::7, 1, 0] = False
    data['valid'][6::7, :] = False
    data['mass'][-1] *= 2
    check(data)


@pytest.mark.parametrize('cuts,radius', [([0, .25, .25, 1], 1), ([.25, 1], 1), ([0, 1], 0), ([0, 1], np.nan)])
def test_invalid_quadrature(cuts, radius):
    with pytest.raises(ValueError):
        Samples(EDGES, cuts, radius)
