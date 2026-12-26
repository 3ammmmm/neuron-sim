"""MPM stage layout: bindings, exchange schema, native handoffs between the reference stages and kernel ports.

The kernel-port cases build the particle-to-grid kernel and run it in the NKI simulator.
"""

from dataclasses import FrozenInstanceError, replace
from inspect import signature
from math import prod

import numpy as np
import pytest

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.mpm.core import mpm_layout as layout
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_particle_grid import run
from neuron_sim.types import Binding


def test_bindings_and_native_parameters():
    assert layout.BINDINGS == (
        Binding('mpm_particle_grid', ('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid'),
                ('grid_mass', 'grid_momentum')),
        Binding('mpm_grid_update', ('grid_mass', 'grid_momentum', 'grid_force'), ('grid_velocity',)),
        Binding('mpm_grid_to_particle', ('grid_velocity', 'node_index', 'weight', 'particle_valid', 'neighbor_valid'),
                ('particle_velocity_new',)),
        Binding('mpm_particle_advection', ('particle_position', 'particle_velocity_new', 'particle_valid'),
                ('particle_position',)),
    )
    for stage, function in ((layout.P2G, run), (layout.UPDATE, mpm_grid_update),
                            (layout.G2P, mpm_grid_to_particle), (layout.ADVECT, mpm_particle_advection)):
        assert tuple(key for key, _ in stage.inputs) == tuple(signature(function).parameters)


def test_exchange_schema_and_integer_sizes():
    sides = [np.int32(2), 3, 4]
    spec = layout.Layout(np.int64(7), np.uint32(5), sides, np.int16(6), np.float32)
    sides[0] = 9
    assert spec.grid_shape == (2, 3, 4)
    assert (spec.nenv, spec.nparticle, spec.nnode, spec.nneighbor) == (7, 5, 24, 6)
    assert all(type(size) is int for size in (spec.nenv, spec.nparticle, spec.nnode, spec.nneighbor, *spec.grid_shape))
    expected = {
        'particle_position': ((5, 3), 'real'), 'particle_velocity': ((5, 3), 'real'),
        'particle_velocity_new': ((5, 3), 'real'), 'particle_mass': ((5,), 'real'),
        'particle_valid': ((5,), 'bool'), 'grid_mass': ((24,), 'real'),
        'grid_momentum': ((24, 3), 'real'), 'grid_force': ((24, 3), 'real'), 'grid_velocity': ((24, 3), 'real'),
        'node_index': ((5, 6), 'int'), 'weight': ((5, 6), 'real'), 'neighbor_valid': ((5, 6), 'bool'),
    }
    assert spec.fields.keys() == expected.keys() == {
        name for binding in layout.BINDINGS for name in binding.reads + binding.writes
    }
    for name, field in spec.fields.items():
        shape, kind = expected[name]
        assert (field.name, field.kind, field.put, field.get) == (name, kind, name, None)
        assert field_shapes(field, None) == (shape, shape)
        dtype = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}[kind]
        value = np.zeros((7, *shape), dtype)
        assert spec.check(name, value) is value


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('nenv', 'width'), [(1, 1), (7, 2), (129, 5)])
def test_real_handoffs_and_reused_layout(dtype, nenv, width):
    spec = layout.Layout(nenv, 3, (2, 3, 4), width, dtype)
    before = (spec.fields, layout.BINDINGS, hash(spec))
    for offset in (0, 8):
        speed = np.arange(nenv, dtype=dtype) + offset
        position = np.full((nenv, 3, 3), [1, 0, 1], dtype)
        velocity = np.full_like(position, [0, 2, -4])
        velocity[:, 0, 0] = speed + 4
        velocity[:, 1, 0] = speed
        state = dict(particle_position=position, particle_velocity=velocity,
                     particle_mass=np.full((nenv, 3), [1, 3, 100], dtype),
                     particle_valid=np.full((nenv, 3), [True, True, False], bool))
        args = spec.arguments(layout.P2G, state, origin=[0, 0, 0], spacing=1)
        assert args['position'] is position and args['velocity'] is velocity
        assert args['mass'] is state['particle_mass'] and args['valid'] is state['particle_valid']
        state.update(spec.outputs(layout.P2G, run(**args)))
        mass = np.zeros((nenv, 24), dtype)
        mass[:, 13] = 4
        momentum = np.zeros((nenv, 24, 3), dtype)
        momentum[:, 13] = np.stack((4 * speed + 4, np.full(nenv, 8), np.full(nenv, -16)), axis=1)
        np.testing.assert_array_equal(state['grid_mass'], mass, strict=True)
        np.testing.assert_array_equal(state['grid_momentum'], momentum, strict=True)

        state['grid_force'] = np.full_like(momentum, [0, 8, 0])
        args = spec.arguments(layout.UPDATE, state, gravity=[0, 0, 2], dt=0.5)
        for key in ('mass', 'momentum', 'force'):
            assert args[key] is state['grid_' + key]
        assert args['mass_floor'] == 0                                       # left out: no floor
        state.update(spec.outputs(layout.UPDATE, mpm_grid_update(**args)))
        grid = np.zeros_like(momentum)
        grid[:, 13] = [0, 3, -3]
        grid[:, 13, 0] = speed + 1
        np.testing.assert_array_equal(state['grid_velocity'], grid, strict=True)

        shape = (nenv, 3, width)
        indices = np.full(shape, -1, np.int32)
        indices[:, :, -1] = 13
        weights = np.ones(shape, dtype)
        weights[:, 1, -1] = 0.5
        state.update(node_index=indices, weight=weights, neighbor_valid=indices >= 0)
        args = spec.arguments(layout.G2P, state)
        for key in ('grid_velocity', 'node_index', 'weight', 'particle_valid', 'neighbor_valid'):
            assert args[key] is state[key]
        state.update(spec.outputs(layout.G2P, mpm_grid_to_particle(**args)))
        recovered = np.zeros_like(position)
        recovered[:, 0] = grid[:, 13]
        recovered[:, 1] = grid[:, 13] / 2
        np.testing.assert_array_equal(state['particle_velocity_new'], recovered, strict=True)

        step = np.where(np.arange(nenv) % 2, 0.25, 0.5).astype(dtype)
        args = spec.arguments(layout.ADVECT, state, dt=step)
        assert args['position'] is position and args['particle_valid'] is state['particle_valid']
        assert args['velocity_new'] is state['particle_velocity_new']
        expected = position + step[:, None, None] * recovered
        state.update(spec.outputs(layout.ADVECT, mpm_particle_advection(**args)))
        np.testing.assert_array_equal(state['particle_position'], expected, strict=True)
        assert (spec.fields, layout.BINDINGS, hash(spec)) == before


@pytest.mark.parametrize(('key', 'value', 'error'), [
    ('nenv', True, TypeError), ('nparticle', 3.0, TypeError), ('nneighbor', np.bool_(True), TypeError),
    ('grid_shape', (2, 3.0, 4), TypeError), ('grid_shape', (2, True, 4), TypeError),
    ('grid_shape', (2, 3), ValueError), ('grid_shape', (2, 1, 4), ValueError),
    ('nenv', -1, ValueError), ('nparticle', -1, ValueError), ('nneighbor', -1, ValueError),
    ('dtype', np.float16, TypeError),
])
def test_invalid_dimensions(key, value, error):
    with pytest.raises(error):
        replace(layout.Layout(7, 5, (2, 3, 4), 2), **{key: value})


@pytest.mark.parametrize(('name', 'shape', 'dtype', 'error'), [
    ('particle_velocity', (7, 24, 3), float, ValueError), ('grid_force', (7, 5, 3), float, ValueError),
    ('weight', (7, 5), float, ValueError), ('neighbor_valid', (7, 5, 1), bool, ValueError),
    ('node_index', (7, 2, 5), np.int32, ValueError), ('particle_valid', (1, 5), bool, ValueError),
    ('grid_mass', (7, 24), np.float32, TypeError), ('particle_valid', (7, 5), np.int32, TypeError),
    ('node_index', (7, 5, 2), np.int64, TypeError), ('weight', (7, 5, 2), np.int32, TypeError),
    ('mass', (7, 5), float, KeyError),
])
def test_invalid_field(name, shape, dtype, error):
    with pytest.raises(error, match=name):
        layout.Layout(7, 5, (2, 3, 4), 2).check(name, np.zeros(shape, dtype))


def test_no_stale_dimensions_or_implicit_broadcast():
    old = layout.Layout(7, 5, (2, 3, 4), 2)
    new = layout.Layout(7, 4, (3, 3, 4), 3)
    for name, field in old.fields.items():
        dtype = {'real': float, 'int': np.int32, 'bool': bool}[field.kind]
        value = np.zeros((7, *field.shape), dtype)
        with pytest.raises(ValueError, match=name):
            new.check(name, value)
        old.check(name, value)
    with pytest.raises(ValueError, match='grid_mass'):
        old.outputs(layout.P2G, (np.zeros((7, 3, 2, 4)), np.zeros((7, 2, 3, 4, 3))))
    with pytest.raises(ValueError, match='particle_velocity_new'):
        old.outputs(layout.G2P, np.zeros((7, 1, 3)))
    state = dict(grid_mass=np.zeros((7, 24)), grid_momentum=np.zeros((7, 24, 3)), grid_force=np.zeros((1, 24, 3)))
    with pytest.raises(ValueError, match='grid_force'):
        old.arguments(layout.UPDATE, state, gravity=np.zeros(3), dt=1)
    state['grid_force'] = np.zeros((7, 24, 3))
    with pytest.raises(ValueError, match='dt'):
        old.arguments(layout.UPDATE, state, gravity=np.zeros(3), dt=np.ones(7))
    with pytest.raises(ValueError, match='gravity'):
        old.arguments(layout.UPDATE, state, gravity=np.zeros((1, 3)), dt=1)


def test_zero_slots_preserve_axes():
    spec = layout.Layout(0, 0, (2, 2, 2), 0)
    spec.check('node_index', np.empty((0, 0, 0), np.int32))
    result = spec.outputs(layout.P2G, (np.empty((0, 2, 2, 2)), np.empty((0, 2, 2, 2, 3))))
    assert result['grid_momentum'].shape == (0, 8, 3)


@pytest.mark.parametrize('nenv,count,grid,width', [
    (1, 0, (3, 2, 4), 0), (7, 7, (7, 2, 3), 2), (129, 24, (2, 3, 4), 5),
])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_native_and_exchange(nenv, count, grid, width, dtype):
    spec = layout.Layout(nenv, count, grid, width, dtype)
    position = np.ones((nenv, count, 3), dtype)
    mass = np.ones((nenv, count), dtype)
    velocity = np.full_like(position, (2, 4, 6))
    valid = np.ones((nenv, count), bool)
    origin = np.zeros(3, dtype)
    spacing = dtype(1)
    nodes = prod(grid)
    index = grid[1] * grid[2] + grid[2] + 1
    grid_mass, momentum = run(position, mass, velocity, valid, origin, spacing, grid)
    force = np.zeros((nenv, nodes, 3), dtype)
    gravity = np.zeros(3, dtype)
    step = dtype(0.5)
    flat_mass = grid_mass.reshape(nenv, nodes)
    flat_momentum = momentum.reshape(nenv, nodes, 3)
    grid_velocity = mpm_grid_update(flat_mass, flat_momentum, force, gravity, step)
    indices = np.full((nenv, count, width), index, np.int32)
    weights = np.ones(indices.shape, dtype)
    neighbors = np.ones(indices.shape, bool)
    recovered = mpm_grid_to_particle(grid_velocity, indices, weights, valid, neighbors)
    steps = np.arange(nenv, dtype=dtype)
    advanced = mpm_particle_advection(position, recovered, steps, valid)
    arrays = dict(particle_position=position, particle_mass=mass, particle_velocity=velocity,
                  particle_valid=valid, grid_mass=flat_mass, grid_momentum=flat_momentum,
                  grid_force=force, grid_velocity=grid_velocity, node_index=indices, weight=weights,
                  neighbor_valid=neighbors, particle_velocity_new=recovered)
    assert spec.exchange.keys() == spec.logical.keys() == spec.fields.keys() == arrays.keys()
    for name, value in arrays.items():
        if name.startswith('grid_'):
            axes = ('node',)
            logical = ('x', 'y', 'z')
            shape = grid
        elif name in ('node_index', 'weight', 'neighbor_valid'):
            axes = logical = ('particle', 'neighbor')
            shape = (count, width)
        else:
            axes = logical = ('particle',)
            shape = (count,)
        if value.ndim == 3 and len(axes) == 1:
            axes += ('component',)
            logical += ('component',)
            shape += (3,)
        assert spec.check(name, value, axes=('env', *axes)) is value
        assert spec.logical[name] == layout.Tensor(logical, shape, value.dtype)
        assert spec.fields[name].shape == value.shape[1:]

    cases = (
        (layout.P2G, run, (position, mass, velocity, valid, origin, spacing, grid),
         dict(grid_mass=grid_mass, grid_momentum=momentum)),
        (layout.UPDATE, mpm_grid_update, (flat_mass, flat_momentum, force, gravity, step, dtype(0)),
         dict(grid_velocity=grid_velocity)),
        (layout.G2P, mpm_grid_to_particle, (grid_velocity, indices, weights, valid, neighbors),
         dict(particle_velocity_new=recovered)),
        (layout.ADVECT, mpm_particle_advection, (position, recovered, steps, valid), dict(particle_position=advanced)),
    )
    for stage, function, inputs, outputs in cases:
        args = signature(function).bind(*inputs).arguments
        native = spec.native(stage)
        params = spec.parameters(stage)
        assert tuple(args) == tuple(key for key, _ in stage.inputs)
        assert tuple(outputs) == stage.writes
        assert native.keys() == (args.keys() - params.keys()) | outputs.keys()
        for key, name in stage.inputs:
            if name is None:
                value = np.asarray(args[key])
                assert (value.shape, value.dtype) in [(item.shape, item.dtype) for item in params[key]]
            else:
                assert args[key] is arrays[name]
                assert native[key] == spec.exchange[name]
        for name, value in outputs.items():
            assert (native[name].shape, native[name].dtype) == (value.shape, value.dtype)
            if stage == layout.P2G:
                assert native[name].axes == ('env', *spec.logical[name].axes)
            else:
                assert native[name] == spec.exchange[name]
    assert [item.shape for item in spec.parameters(layout.P2G)['spacing']] == [(), (3,)]
    assert [item.axes for item in spec.parameters(layout.ADVECT)['dt']] == [(), ('env',)]
    assert [item.shape for item in spec.parameters(layout.UPDATE)['dt']] == [()]


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,count,grid,groups', [(1, 2, (2, 3, 4), 1), (129, 5, (3, 2, 2), 2)])
def test_kernel_ports(nenv, count, grid, groups):
    from neuron_sim.mpm.core import mpm_particle_to_grid as kernel

    spec = layout.Layout(nenv, count, grid, dtype=np.float32)
    model = kernel.Grid(count, (0, 0, 0), 1, grid)
    program = kernel.build(model, G=groups)
    assert layout.P2G_LOCAL.binding == kernel.BINDING
    assert tuple(signature(kernel.run).parameters) == tuple(key for key, _ in layout.P2G_LOCAL.inputs)
    assert dict(layout.P2G_LOCAL.inputs) == dict(position='particle_position', mass='particle_mass',
                                                 velocity='particle_velocity', valid='particle_valid',
                                                 origin=None, spacing=None, grid_shape=None)
    ports = spec.kernel_ports(groups)
    assert tuple(ports) == program.reads + program.writes
    inputs = []
    for key, shape, dtype in zip(program.reads, program.shapes, program.dtypes, strict=True):
        assert (ports[key].shape, ports[key].dtype) == (shape, dtype)
        assert ports[key].axes == ('lane', 'group', 'particle', 'scalar' if key in ('mass', 'valid') else 'component')
        inputs.append(np.ones(shape, dtype))
    outputs = program.simulate_batch(*inputs)
    index = grid[1] * grid[2] + grid[2] + 1
    for key, value in zip(program.writes, outputs, strict=True):
        axes = ('lane', 'group', 'node', 'scalar' if key == 'grid_mass' else 'component')
        ports[key].check(key, value, axes)
        expected = np.zeros_like(value)
        expected[:, :, index] = count
        np.testing.assert_array_equal(value, expected)
    assert spec.native(layout.P2G_LOCAL) == spec.native(layout.P2G)
    assert spec.native(layout.P2G_LOCAL)['valid'].dtype == np.bool_
    assert spec.parameters(layout.P2G_LOCAL) == spec.parameters(layout.P2G)


@pytest.mark.simulator
@pytest.mark.parametrize('groups', [1, 2])
def test_kernel_environment_packing(groups):
    from neuron_sim.mpm.core import mpm_particle_to_grid as kernel

    spec = layout.Layout(129, 1, (2, 2, 2), dtype=np.float32)
    masses = np.arange(129, dtype=np.float32)[:, None]
    vectors = np.ones((129, 1, 3), np.float32)
    data = kernel.ParticleData(129, np.float32, vectors, masses, vectors, masses > 0,
                               np.empty((129, 2, 2, 2), np.float32), np.empty((129, 2, 2, 2, 3), np.float32))
    program = kernel.build(kernel.Grid(1, (0, 0, 0), 1, (2, 2, 2)), G=groups)
    batches = list(program.batches(data))
    assert len(batches) == (2 if groups == 1 else 1)
    ports = spec.kernel_ports(groups)
    for batch, (_, mass, _, valid) in enumerate(batches):
        for key, value in [('mass', mass), ('valid', valid)]:
            ports[key].check(key, value, ('lane', 'group', 'particle', 'scalar'))
        env = batch * 128 * groups + np.arange(128)[:, None] * groups + np.arange(groups)
        expected = np.where(env < 129, env, 0)
        np.testing.assert_array_equal(mass[:, :, 0, 0], expected)
        np.testing.assert_array_equal(valid[:, :, 0, 0], expected > 0)


def test_kernel_boundary():
    spec = layout.Layout(7, 0, (2, 3, 4))
    assert spec.exchange['particle_position'].shape == (7, 0, 3)
    assert spec.kernel_ports()['position'].shape == (128, 1, 1, 3)
    assert spec.native(layout.P2G_LOCAL)['position'].dtype == np.float32
    assert spec.native(layout.P2G)['position'].dtype == np.float64
    with pytest.raises(TypeError, match='float32'):
        spec.arguments(layout.P2G_LOCAL, {})


@pytest.mark.parametrize('name,axes', [
    ('particle_mass', ('particle', 'env')), ('grid_mass', ('env', 'particle')),
    ('particle_velocity', ('env', 'node', 'component')), ('grid_velocity', ('node', 'env', 'component')),
    ('particle_velocity', ('env', 'particle')), ('weight', ('env', 'neighbor', 'particle')),
])
def test_ambiguous_axes(name, axes):
    spec = layout.Layout(24, 24, (2, 3, 4), 24)
    shape = (24, 24) if name.endswith('mass') else (24, 24, 24 if name == 'weight' else 3)
    with pytest.raises(ValueError, match='axes'):
        spec.check(name, np.empty(shape), axes=axes)


def test_invalid_arrays():
    spec = layout.Layout(7, 3, (2, 3, 4))
    with pytest.raises(ValueError, match='shape'):
        spec.check('particle_position', np.empty((7, 3)))
    with pytest.raises(TypeError, match='float64'):
        spec.check('grid_velocity', np.empty((7, 24, 3), np.float32))
    with pytest.raises(TypeError, match='int32'):
        spec.kernel_ports()['valid'].check('valid', np.empty((128, 1, 3, 1), bool),
                                           ('lane', 'group', 'particle', 'scalar'))


@pytest.mark.parametrize('nenv,count,grid,groups,error', [
    (-1, 4, (2, 3, 4), 1, ValueError), (1, -1, (2, 3, 4), 1, ValueError),
    (1, True, (2, 3, 4), 1, TypeError), (7, 2, (2, 3), 1, ValueError),
    (7, 2, (2, 1, 4), 1, ValueError), (7, 2, (2, 3.0, 4), 1, TypeError),
    (7, 2, (2, 3, 4), 0, ValueError), (7, 2, (2, 3, 4), True, TypeError),
])
def test_invalid_sizes(nenv, count, grid, groups, error):
    with pytest.raises(error):
        layout.Layout(nenv, count, grid).kernel_ports(groups)


def test_read_only_metadata():
    spec = layout.Layout(129, 10**8, (2000, 3000, 4000))
    assert spec.exchange['grid_mass'].shape == (129, 24_000_000_000)
    for mapping in (spec.logical, spec.exchange, spec.native(layout.P2G), spec.parameters(layout.P2G),
                    spec.kernel_ports()):
        with pytest.raises(TypeError):
            mapping['extra'] = None
    with pytest.raises(FrozenInstanceError):
        spec.logical['particle_mass'].axes = ('node',)
