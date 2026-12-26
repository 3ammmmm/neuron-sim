"""Compare every wall exchange port before and after trn2 lowering.

Analytic checks for the moving solid wall substep.
"""

import inspect
from itertools import count
from math import pi
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.coupling.deformable.sph_fem_wall.reference import sph_fem_wall as numpy_ref
from neuron_sim.coupling.deformable.sph_fem_wall import static as declaration
from neuron_sim.coupling.deformable.sph_fem_wall.reference import BINDING, WallStep, sph_fem_wall
from tests.support import compiled as compile_support
from tests.support.chip_probe import resources

LIMIT = 16 * float(np.finfo(np.float32).eps)
POLY = 315 / (64 * pi)
PRECISIONS = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _check(frame, actual, expected):
    worst = (0., '')
    for name, result, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert result.shape == ref.shape and result.dtype == ref.dtype, name
        if ref.dtype == np.bool_:
            exact(result, ref, err_msg=name)
            continue
        assert ref.dtype == np.float32
        for classify in (np.isnan, np.isposinf, np.isneginf):
            exact(classify(result), classify(ref), err_msg=name)
        finite = np.isfinite(ref)
        target = ref[finite].astype(np.float64)
        error = abs(result[finite].astype(np.float64) - target) / (1 + abs(target))
        worst = max(worst, (float(error.max(initial=0)), name))
        if name in ('position', 'velocity', 'pos', 'vel'):
            frozen = frame['fixed'] if name in ('position', 'velocity') else ~frame['valid'] | expected.bad_mass
            frozen = frozen | (np.broadcast_to(frame['dt'], (len(ref),))[:, None] == 0)
            exact(result[frozen].view(np.uint32), ref[frozen].view(np.uint32), err_msg=name)
        else:
            exact(result[ref == 0], 0., err_msg=name)
    assert worst[0] <= LIMIT, worst


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.deformable.sph_fem_wall import kernel

    serial = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = compile_support.namespace()['compile_trn2']

    def compare(frame, group=1, leaf=None):
        ref = numpy_ref(**frame)
        model, data = kernel.bind(**frame)
        leaf = leaf or kernel.build(model, G=group)
        assert kernel.BINDING is BINDING and leaf.reads == BINDING.reads and leaf.writes == BINDING.writes
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = []
        for inputs in leaf.batches(data):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = leaf.simulate_batch(*inputs)
            else:
                folder = tmp_path / str(next(serial))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    path, outputs = compile_trn2(leaf.function, *inputs, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(path) == folder / 'kernel.neff' and Path(path).stat().st_size
                stats = resources(folder)
                assert stats['instructions']['DMA'] == leaf.instructions['DMA']
                assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                log = (folder / 'log-neuron-cc.txt').read_text()
                assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            batch = []
            for tile, expected in zip(outputs, ref, strict=True):
                assert tile.shape == (128, group, max(1, expected.shape[1]), 3 if expected.ndim == 3 else 1)
                if expected.dtype == np.bool_:
                    assert tile.dtype == np.int32 and ((tile == 0) | (tile == 1)).all()
                    tile = tile.astype(bool)
                batch.append(tile.reshape(128 * group, -1, *expected.shape[2:])[:, :expected.shape[1]])
            batches.append(batch)
        actual = kernel.WallStep(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))
        _check(frame, actual, ref)
        return actual

    return compare


@pytest.mark.parametrize('mode', ['stretch', 'translate', 'reverse', 'tilt', 'fixed', 'support', 'stationary',
                                  'negative_pressure', 'no_pressure', 'inviscid', 'coincident', 'separated',
                                  'no_samples', 'no_particles', 'disabled', 'zero_mass', 'bad_mass', 'surface',
                                  'material'])
def test_wall(launch, mode):
    frame = scene(np.float32, 1 if mode == 'stretch' else 7)
    if mode == 'translate':
        frame['velocity'][:] = [1, -.5, .25]
    elif mode == 'reverse':
        frame.update(faces=frame['faces'][:, ::-1], weights=frame['weights'][:, ::-1])
    elif mode == 'tilt':
        frame['position'][:, 2, 2] = np.arange(7) / 16
    elif mode == 'fixed':
        frame['fixed'][:] = True
        frame['inv_mass'][:] = np.nan
    elif mode == 'support':
        frame['fixed'][::2, 1] = True
    elif mode == 'stationary':
        frame['dt'] = 0
    elif mode == 'negative_pressure':
        frame['reference_density'] = 9
    elif mode == 'no_pressure':
        frame['pressure_coefficient'] = 0
    elif mode == 'inviscid':
        frame['viscosity'] = 0
    elif mode == 'coincident':
        frame['pos'][:, 0, 2] = 0
    elif mode == 'separated':
        frame['pos'][:, 0, 2] = 2
    elif mode == 'no_samples':
        frame.update(faces=frame['faces'][:0], weights=frame['weights'][:0])
    elif mode == 'no_particles':
        for name in ('pos', 'vel', 'mass', 'valid'):
            frame[name] = frame[name][:, :0]
    elif mode == 'disabled':
        frame['valid'][::2] = False
        frame['pos'][::2] = np.nan
    elif mode == 'zero_mass':
        frame['mass'][:] = 0
    elif mode == 'bad_mass':
        frame['mass'][:4, 0] = [-1, np.nan, np.inf, -np.inf]
        frame['valid'][1] = False
    elif mode == 'surface':
        frame['surface_density'] = np.arange(7)[:, None] / 4
    elif mode == 'material':
        frame.update(smoothing_length=1.25, reference_density=np.arange(7)[:, None] / 4,
                     pressure_coefficient=np.arange(7)[:, None] / 8)
    result = launch(frame)
    if mode == 'stretch':
        exact(result.boundary_vel, [[[.25, .5, 0]]])
        exact(result.reaction, -(result.pressure_force + result.viscosity_force))


def _shared(count):
    frame = scene(np.float32, count)
    for name, extra in [('position', [0, 0, 1]), ('velocity', [0, -.5, 1]), ('pos', [.75, .375, .25]),
                        ('vel', [.125, .25, .5])]:
        frame[name] = np.concatenate((frame[name], np.broadcast_to(np.float32(extra), (count, 1, 3))), axis=1)
    frame.update(faces=np.array([[0, 1, 2], [1, 0, 3]]), weights=np.array([[.5, .25, .25], [.25, .5, .25]]),
                 surface_density=[1, 2], mass=np.tile(np.float32([2, 1]), (count, 1)), valid=np.ones((count, 2), bool),
                 inv_mass=[.5, 1, .25, .5], fixed=np.zeros((count, 4), bool), dt=.03125)
    frame['fixed'][::2, 0] = True
    return frame


@pytest.mark.parametrize('group', [1, 2])
def test_shared(launch, group):
    frame = _shared(7)
    result = launch(frame, group)
    assert (result.reaction != 0).any(axis=2).all()
    exact(result.support_reaction[::2, 0], -result.node_force[::2, 0])
    assert (result.node_force[:, 0] != 0).any()


@pytest.mark.simulator
def test_continuous_batches(launch):
    from neuron_sim.coupling.deformable.sph_fem_wall import kernel

    frame = _shared(129)
    index = np.arange(129)
    frame['dt'] = index / 4096
    frame['position'][:, 1, 0] += index / 512
    frame['velocity'][:, 2, 2] = index / 256
    frame['origin'] = np.column_stack((index / 256, -index / 256, index / 512))
    frame['valid'][::5, 1] = False
    frame['position'][64, 2] = 0
    model, _ = kernel.bind(**frame)
    leaf = kernel.build(model)
    first = launch(frame, leaf=leaf)
    exact(first.boundary_valid[64], [False, True])
    for name in ('pos', 'vel', 'position', 'velocity'):
        frame[name] = getattr(first, name)
    frame['weights'][1] = [.375, .5, .125]
    frame['valid'][:, 1] = ~frame['valid'][:, 1]
    second = launch(frame, leaf=leaf)
    assert not np.array_equal(first.boundary_vel[-1], second.boundary_vel[-1])
    assert not np.array_equal(first.normal[-1], second.normal[-1])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['reaction', 'velocity', 'reduction'])
def test_nki_mutations(monkeypatch, fault):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.deformable.sph_fem_wall import kernel

    original = kernel._exchange
    assemble = kernel._assemble

    def faulty(cx, active):
        if fault == 'velocity':
            cx.fields['boundary_vel'] = cx.binary('fill', cx.fields['boundary_vel'], 0.)
        original(cx, active)
        reaction = cx.fields['reaction']
        if fault == 'reaction':
            cx.issue('neg', reaction, reaction)

    def drop_sample(cx):
        reaction = cx.fields['reaction']
        partial = cx.binary('copy', reaction)
        cx.issue('fill', partial.rows(1, 1), partial.rows(1, 1), 0.)
        cx.fields['reaction'] = partial
        assemble(cx)
        cx.fields['reaction'] = reaction

    monkeypatch.setattr(kernel, '_exchange', faulty)
    if fault == 'reduction':
        monkeypatch.setattr(kernel, '_assemble', drop_sample)
    frame = _shared(1)
    ref = numpy_ref(**frame)
    with _testing.simulator_only():
        result = kernel.run(**frame)
    with pytest.raises(AssertionError):
        _check(frame, result, ref)


@pytest.mark.simulator
@pytest.mark.parametrize(('name', 'value'), [('weights', [[1., -.5, .5]]), ('weights', [[.5, .5, .25]]),
                                            ('dt', np.nan), ('inv_mass', 0), ('surface_density', -1)])
def test_nki_invalid_input(name, value):
    from neuron_sim.coupling.deformable.sph_fem_wall import kernel

    with pytest.raises(ValueError):
        kernel.bind(**{**scene(np.float32), name: value})


def close(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(np.float64) - expected) / ((1 + abs(expected)) * 16 * np.finfo(actual.dtype).eps)
    assert np.all(ratio <= 1), (actual, expected, ratio)


def scene(dtype=np.float64, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(pos=batch([[.5, .25, .5]]), vel=batch([[0, 0, 0]]), mass=batch([2]),
                valid=np.ones((count, 1), bool), position=batch([[0, 0, 0], [2, 0, 0], [0, 1, 0]]),
                velocity=batch([[0, 0, 0], [1, 0, 0], [0, 2, 0]]), inv_mass=batch([.5, 1, .25]),
                fixed=np.zeros((count, 3), bool), faces=np.array([[0, 1, 2]]), weights=np.array([[.5, .25, .25]]),
                surface_density=3, smoothing_length=1, reference_density=1, pressure_coefficient=2,
                viscosity=.5, dt=.125, origin=np.array([1, -1, .25]))


def test_contract():
    assert declaration.STAGES == ()
    assert BINDING is declaration.BINDING
    assert BINDING.segment == 'sph_fem_wall'
    assert tuple(inspect.signature(sph_fem_wall).parameters) == BINDING.reads
    assert WallStep._fields == BINDING.writes


@PRECISIONS
@pytest.mark.parametrize('fixed', [[False] * 3, [True, False, True], [True] * 3])
def test_single_sample(dtype, fixed):
    data = scene(dtype)
    data['fixed'][0] = fixed
    result = sph_fem_wall(**data)
    for name, field in result._asdict().items():
        assert field.dtype == (np.bool_ if name in ('bad_mass', 'boundary_valid') else dtype)
    exact(result.boundary_valid, [[True]])
    exact(result.bad_mass, [[False]])
    exact(result.boundary_pos, [[[.5, .25, 0]]])
    exact(result.boundary_vel, [[[.25, .5, 0]]])
    exact(result.normal, [[[0, 0, 1]]])
    exact(result.area, [[1]])
    exact(result.boundary_mass, [[3]])
    increment = 3 * POLY * 27 / 64
    density = 2 * POLY + increment
    pressure = 2 * (density - 1)
    thrust = 36 * pressure * POLY * (9 / 16) / density**2
    drag = 3 * 45 / (2 * pi * density**2)
    close(result.increment, [[increment]])
    close(result.density, [[density]])
    close(result.pressure, [[pressure]])
    close(result.pressure_force, [[[0, 0, thrust]]])
    close(result.viscosity_force, [[[drag / 4, drag / 2, 0]]])
    force = np.array([[[drag / 4, drag / 2, thrust]]])
    load = -force * np.array([.5, .25, .25])[None, :, None]
    support = np.where(data['fixed'][..., None], -load, 0)
    close(result.reaction, -force)
    close(result.node_force, load)
    close(result.support_reaction, support)
    close(result.torque, np.cross([-.5, 1.25, -.25], -force))
    close(result.vel, force / 16)
    close(result.pos, data['pos'] + force / 128)
    speed = data['velocity'] + (load + support) * data['inv_mass'][..., None] / 8
    close(result.velocity, speed)
    close(result.position, data['position'] + np.where(data['fixed'][..., None], 0, speed / 8))
    for name in ('position', 'velocity'):
        exact(getattr(result, name)[:, fixed], data[name][:, fixed])


@PRECISIONS
def test_translation_and_winding(dtype):
    data = scene(dtype)
    data['velocity'][:] = data['vel'][:] = [1, -.5, .25]
    data['faces'] = np.array([[2, 1, 0]])
    data['weights'] = np.array([[.25, .25, .5]])
    data['pressure_coefficient'] = 0
    result = sph_fem_wall(**data)
    exact(result.normal, [[[0, 0, -1]]])
    exact(result.boundary_vel, data['vel'])
    exact(result.viscosity_force, 0)
    exact(result.node_force, 0)
    exact(result.pos, data['pos'] + data['vel'] / 8)
    exact(result.position, data['position'] + data['velocity'] / 8)


@PRECISIONS
def test_coincident_edge_samples(dtype):
    data = scene(dtype)
    data.update(position=np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 2]]], dtype=dtype),
                velocity=np.zeros((1, 4, 3), dtype=dtype), inv_mass=1, fixed=False, smoothing_length=2,
                faces=np.array([[0, 1, 2], [1, 0, 3]]), weights=np.array([[.75, .25, 0], [.25, .75, 0]]))
    data['pos'][:] = [.5, 0, 0]
    data['vel'][:] = [-1, 0, 0]
    result = sph_fem_wall(**data)
    rho = 11 * POLY / 8
    drag = 3 * 45 / (32 * pi * rho**2)
    exact(result.normal, [[[0, 0, 1], [0, 1, 0]]])
    exact(result.area, [[1, 2]])
    exact(result.pressure_force, 0)
    close(result.density, [[rho]])
    close(result.viscosity_force, [[[3 * drag, 0, 0]]])
    close(result.reaction, [[[-drag, 0, 0], [-2 * drag, 0, 0]]])
    close(result.node_force[0, :, 0], [-2.25 * drag, -.75 * drag, 0, 0])


@PRECISIONS
def test_second_frame(dtype):
    data = scene(dtype)
    data['velocity'][0, 2, 2] = 1
    first = sph_fem_wall(**data)
    assert np.all(first.velocity != data['velocity'])
    for name in ('position', 'velocity', 'pos', 'vel'):
        data[name] = getattr(first, name)
    second = sph_fem_wall(**data)
    start, middle, end = first.position[0].astype(float)
    point = (2 * start + middle + end) / 4
    speed = np.array([.5, .25, .25]) @ first.velocity[0]
    vector = np.cross(middle - start, end - start) / 2
    area = np.linalg.norm(vector)
    close(second.boundary_pos, [[point]])
    close(second.boundary_vel, [[speed]])
    close(second.area, [[area]])
    close(second.normal, [[vector / area]])
    delta = first.pos[0, 0].astype(float) - point
    distance = np.linalg.norm(delta)
    assert 0 < distance < 1
    mass = 3 * area
    density = POLY * (2 + mass * (1 - distance**2)**3)
    thrust = 48 * mass * POLY * (density - 1) * (1 - distance**2)**2 / density**2
    drag = mass * 45 * (1 - distance) / (pi * density**2)
    close(second.density, [[density]])
    close(second.pressure_force, [[thrust * delta]])
    close(second.viscosity_force, [[drag * (speed - first.vel[0, 0])]])


@pytest.mark.parametrize('viscosity', [0, .5])
@pytest.mark.parametrize('origin', [[0, 0, 0], [1, -1, .25]])
def test_shared_nodes_and_budget(viscosity, origin):
    data = scene()
    data.update(pos=np.array([[[.5, .25, .5], [1., .25, .5]]]), vel=np.zeros((1, 2, 3)),
                mass=np.array([[2., 1.]]), valid=np.ones((1, 2), bool), viscosity=viscosity, origin=origin,
                faces=np.array([[0, 1, 2], [1, 2, 0]]), weights=np.array([[.5, .25, .25], [.5, .25, .25]]),
                surface_density=[1, 2], dt=.25)
    data['fixed'][0, 0] = True
    result = sph_fem_wall(**data)
    points = np.array([[.5, .25, 0], [1, .25, 0]])
    speeds = np.array([[.25, .5, 0], [.5, .5, 0]])
    densities = POLY * np.array([2 + 2 * .75**3 + 2 * .5**3, 1 + 4 * .75**3 + .5**3])
    close(result.density[0], densities)
    reactions = np.zeros((2, 3))
    couple = np.zeros(3)
    for particle, rho in enumerate(densities):
        for sample, point in enumerate(points):
            arm = data['pos'][0, particle] - point
            radius = np.linalg.norm(arm)
            factor = (2 - particle) * (1 + sample) / rho**2
            pressure = 24 * POLY * (rho - 1) * (1 - arm @ arm)**2 * arm
            drag = viscosity * 45 / pi * (1 - radius) * speeds[sample]
            reactions[sample] -= factor * (pressure + drag)
            couple += factor * np.cross(arm, drag)
    close(result.reaction[0], reactions)
    loads = np.array([[.5, .25], [.25, .5], [.25, .25]]) @ reactions
    close(result.node_force[0], loads)
    close(result.torque[0], np.cross(points - origin, reactions))
    fluid = result.vel[0] * data['mass'][0, :, None]
    solid = (result.velocity - data['velocity'])[0] / data['inv_mass'][0, :, None]
    impulse = solid - result.support_reaction[0] / 4
    close(fluid.sum(0) + impulse.sum(0), np.zeros(3))
    moment = np.cross(data['position'][0] - origin, impulse).sum(0)
    close(moment, np.cross(points - origin, reactions).sum(0) / 4)
    close(moment + np.cross(data['pos'][0] - origin, fluid).sum(0), couple / 4)


@PRECISIONS
@pytest.mark.parametrize('case', ['separated', 'edge', 'collapsed', 'disabled', 'bad_mass', 'empty'])
def test_no_exchange(dtype, case):
    data = scene(dtype)
    if case in ('separated', 'edge'):
        data['pos'][0, 0, 2] = 2 if case == 'separated' else 1
    elif case == 'collapsed':
        data['position'][0, 2] = [1, 0, 0]
    elif case == 'disabled':
        data['valid'][:] = False
    elif case == 'bad_mass':
        data['mass'][:] = 0
    else:
        data['faces'] = data['faces'][:0]
        data['weights'] = data['weights'][:0]
    result = sph_fem_wall(**data)
    if case == 'collapsed':
        exact(result.boundary_valid, False)
        for field in (result.area, result.normal, result.boundary_mass, result.boundary_pos, result.boundary_vel):
            exact(field, 0)
    exact(result.bad_mass, [[case == 'bad_mass']])
    for field in (result.increment, result.pressure_force, result.viscosity_force, result.node_force,
                  result.reaction, result.torque, result.support_reaction):
        exact(field, 0)
    exact(result.pos, data['pos'])
    exact(result.vel, data['vel'])
    exact(result.velocity, data['velocity'])
    exact(result.position, data['position'] + data['velocity'] / 8)


@PRECISIONS
def test_independent_environments(dtype):
    data = scene(dtype, 129)
    index = np.arange(129)
    scale = 1 + index / 256
    data['position'][:, 1, 0] = 2 * scale
    data['pos'][:, 0, 0] = scale / 2
    data['velocity'][:, 1, 0] = scale
    data['dt'] = index / 1024
    data['fixed'][:, 2] = index % 2 == 0
    data['origin'] = np.column_stack((scale, -scale, scale))
    data['position'][64, 2] = 0
    result = sph_fem_wall(**data)
    area = scale.copy()
    area[64] = 0
    exact(result.area[:, 0], area)
    exact(result.boundary_valid[:, 0], index != 64)
    rho = POLY * (2 + 3 * area * .75**3)
    thrust = 72 * area * (rho - 1) * POLY * .75**2 / rho**2
    drag = 3 * area * 45 / (2 * pi * rho**2)
    force = np.column_stack((drag * scale / 4, drag / 2, thrust))
    close(result.density[:, 0], rho)
    close(result.reaction[:, 0], -force)
    points = np.column_stack((scale / 2, np.full(129, .25), np.zeros(129)))
    close(result.torque[:, 0], np.cross(points - data['origin'], -force))
    close(result.vel[:, 0], force * index[:, None] / 2048)
    close(result.support_reaction[:, 2], np.where(index[:, None] % 2 == 0, force / 4, 0))
    close(result.velocity[:, 1], data['velocity'][:, 1] - force * index[:, None] / 4096)
    exact(result.position[0], data['position'][0])
    exact(result.vel[0], data['vel'][0])


@pytest.mark.parametrize(('key', 'value'), [('weights', [[.25, .25, .25]]), ('weights', [[1, -.5, .5]]),
                                           ('surface_density', -1), ('dt', np.nan), ('inv_mass', 0)])
def test_invalid_input(key, value):
    with pytest.raises(ValueError):
        sph_fem_wall(**{**scene(), key: value})
