"""Model-local MPM exchange, with exact node and material fixtures.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core.mpm_affine_transfer import reference as mpm_affine_transfer
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.mpm.core import mpm_state_layout as state
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_elastic_step.reference import mpm_elastic_step
from neuron_sim.mpm.material.mpm_fluid_stress.reference import mpm_fluid_stress
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_layout import BINDINGS
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from neuron_sim.types import Binding, Data


def _model(particles=3, grid='2 3 4', neighbors=2, planes=0):
    declarations = dict(unrelated=901, mpm_nneighbor=neighbors, mpm_grid_shape=grid,
                        mpm_nparticle=particles, mpm_nplane=planes)
    body = ''.join(f'<numeric name="{key}" data="{value}"/>' for key, value in declarations.items()
                   if value is not None)
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco><custom>{body}</custom></mujoco>'))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('nenv', [0, 1, 7, 129])
def test_exchange(nenv, dtype):
    model = _model(5, planes=4).cast(dtype)
    plan = state.build(model, nenv)
    expected = {}
    for names, tail, kind in [
        ('particle_position particle_velocity particle_velocity_new', (5, 3), 'real'),
        ('particle_mass volume_ratio volume pressure reference_volume lame_lambda shear_modulus '
         'bulk_modulus viscosity', (5,), 'real'),
        ('particle_valid deformation_valid material_valid abnormal flipped', (5,), 'bool'),
        ('velocity_gradient deformation_gradient piola tau stress affine', (5, 3, 3), 'real'),
        ('node_index', (5, 2), 'int'), ('neighbor_valid', (5, 2), 'bool'), ('weight', (5, 2), 'real'),
        ('slot_force weight_gradient', (5, 2, 3), 'real'), ('grid_mass', (24,), 'real'),
        ('grid_position grid_momentum grid_force grid_velocity impulse free_velocity external_force', (24, 3), 'real'),
        ('point normal wall_velocity reaction', (4, 3), 'real'), ('enabled', (4,), 'bool'),
        ('distance friction', (4,), 'real'),
    ]:
        for name in names.split():
            expected[name] = tail, kind
    assert len(plan.FIELDS) == len(expected)
    assert set(plan.fields) == set(expected)
    empty = plan.create()
    assert isinstance(empty, Data)
    values = {}
    for offset, (name, (tail, kind)) in enumerate(expected.items()):
        spec = plan.fields[name]
        assert (spec.name, spec.kind, spec.put, spec.get, spec.tile) == (name, kind, name, None, 'env')
        assert layout.field_shapes(spec, model) == (tail, tail)
        assert layout.tile_shape(spec, model, 2) == (128, 2, *tail)
        target = {'real': dtype, 'int': np.int32, 'bool': np.bool_}[kind]
        shape = (nenv, *tail)
        assert_array_equal(getattr(empty, name), np.zeros(shape, target), strict=True)
        raw = np.arange(np.prod(shape)).reshape(shape) + offset
        values[name] = (raw % 2 if kind == 'bool' else raw).astype(target)
    data = plan.load(values)
    result = plan.get(data)
    for name, value in values.items():
        assert_array_equal(result[name], value, strict=True)
        assert not np.shares_memory(value, getattr(data, name))
        assert not np.shares_memory(result[name], getattr(data, name))


def test_host_extension(monkeypatch):
    model = _model(4)
    other = _model(6, '5 2 3', 27, 2)
    plan = state.build(model, 7)
    extensions = layout.extensions()
    assert not set(plan.fields).intersection(layout.table(None))
    with monkeypatch.context() as local:
        local.setattr(layout, 'extensions', lambda: (*extensions, plan))
        alternate = loader.make_data(other, 1)
        assert alternate.node_index.shape == (1, 6, 27)
        assert alternate.grid_mass.shape == (1, 30)
        assert alternate.reaction.shape == (1, 2, 3)
        data = loader.make_data(model, 7, np.float32)
        data.node_index[:, 3, 1] = np.arange(7) + 13
        data.particle_valid[3, 1] = True
        result = loader.get_data(model, data)
        assert_array_equal(result['node_index'][:, 3, 1], np.arange(7, dtype=np.int32) + 13, strict=True)
        assert result['particle_valid'].sum() == 1 and result['particle_valid'][3, 1]
        assert result['grid_velocity'].shape == (7, 24, 3)
        result['node_index'].fill(0)
        assert data.node_index[6, 3, 1] == 19
    assert not set(plan.fields).intersection(layout.table(None))


def test_alternating_models():
    first, second = _model(0, '2 3 5', 0, None), _model(11, '4 2 7', 27, 2)
    original = state.build(first, 7)
    batch = original.create()
    other = state.build(second, 7)
    again = state.build(first, 1)
    assert batch.weight_gradient.shape == (7, 0, 0, 3)
    assert batch.grid_velocity.shape == (7, 30, 3)
    assert other.create().weight_gradient.shape == (7, 11, 27, 3)
    assert other.create().grid_velocity.shape == (7, 56, 3)
    assert other.create().reaction.shape == (7, 2, 3)
    assert again.create().reaction.shape == (1, 0, 3)
    assert again.create().grid_mass.shape == (1, 30)
    assert original.get(batch)['particle_mass'].shape == (7, 0)
    with pytest.raises(ValueError, match='different layout'):
        other.begin_step(batch)


@pytest.mark.parametrize('options', [dict(particles=None), dict(particles=-1), dict(particles=1.5),
                                     dict(grid='3 2'), dict(grid='2 1 3'), dict(grid='65536 65536 2'),
                                     dict(neighbors=None), dict(neighbors=-1), dict(planes=-1)])
def test_invalid_declarations(options):
    with pytest.raises(ValueError):
        state.build(_model(**options), 1)


def test_binding_ownership():
    plan = state.build(_model(), 7)
    assert state.BINDINGS[:4] == BINDINGS
    assert len({binding.segment for binding in state.BINDINGS}) == len(state.BINDINGS)
    reads, writes = set(), set()
    for binding in state.BINDINGS:
        assert isinstance(binding, Binding)
        assert len(set(binding.reads)) == len(binding.reads)
        assert len(set(binding.writes)) == len(binding.writes)
        reads.update(binding.reads)
        writes.update(binding.writes)
    assert reads | writes == set(plan.fields)
    assert reads - writes == state.READ_ONLY
    assert state.QUADRATIC.writes == mpm_quadratic_transfer.Transfer._fields
    assert state.DEFORM.binding.reads == ('grid_velocity', 'node_index', 'weight_gradient', 'deformation_gradient',
                                          'particle_valid', 'neighbor_valid')
    assert state.ELASTIC.binding.writes == ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid')
    assert set(plan.parameters(state.P2G)) == {'origin', 'spacing', 'grid_shape'}
    assert set(plan.parameters(state.UPDATE)) == {'gravity', 'dt', 'mass_floor'}


def test_equal_extents_and_rejected_inputs():
    plan = state.build(_model(24), 24)
    vector = np.zeros((24, 24, 3))
    for axes in [('particle', 'env', 'component'), ('env', 'node', 'component')]:
        with pytest.raises(ValueError, match='axes'):
            plan.load({'particle_position': vector}, axes={'particle_position': axes})
    with pytest.raises(ValueError, match='shape'):
        plan.load({'grid_mass': np.zeros((24, 2, 3, 4))})
    with pytest.raises(TypeError):
        plan.load({'node_index': np.zeros((24, 24, 2), np.int64)})
    with pytest.raises(TypeError):
        plan.load({'particle_valid': np.ones((24, 24), np.int32)})
    with pytest.raises(TypeError):
        plan.load({'grid_mass': np.zeros((24, 24), np.float32)})
    with pytest.raises(KeyError):
        plan.load({'unknown': vector})
    with pytest.raises(ValueError, match='27'):
        plan.arguments(state.QUADRATIC, plan.create())


def test_reload_and_step(dtype):
    plan = state.build(_model(2, planes=1), 7, dtype)
    inputs = {key: np.ones_like(value) for key, value in plan.get(plan.create()).items()}
    first = plan.load(inputs)
    with pytest.raises(ValueError):
        first.lame_lambda[0, 0] = 12
    retained = set('particle_position particle_velocity deformation_gradient volume_ratio affine particle_mass '
                   'particle_valid reference_volume lame_lambda shear_modulus bulk_modulus viscosity grid_position '
                   'external_force point normal wall_velocity distance friction enabled'.split())
    next_step = plan.begin_step(first)
    for name, value in plan.get(next_step).items():
        assert_array_equal(value, int(name in retained), err_msg=name)
        assert_array_equal(getattr(first, name), 1)
    second = plan.load({'particle_velocity': np.full((7, 2, 3), -4, dtype)})
    for name, value in plan.get(second).items():
        assert_array_equal(value, -4 if name == 'particle_velocity' else 0, err_msg=name)


def _run(plan, data, stage, function, **params):
    return plan.store(stage, data, function(**plan.arguments(stage, data, **params)))


@pytest.mark.simulator
def test_local_kernel_ports():
    from neuron_sim.mpm.core import mpm_particle_to_grid

    plan = state.build(_model(5), 129, np.float32)
    assert state.P2G_LOCAL.binding == mpm_particle_to_grid.BINDING
    data = plan.create()
    args = plan.arguments(state.P2G_LOCAL, data, origin=[0, 0, 0], spacing=1)
    assert args['position'] is data.particle_position and args['valid'] is data.particle_valid
    assert args['grid_shape'] == (2, 3, 4)
    ports = plan.kernel_ports(2)
    assert ports['valid'].shape == (128, 2, 5, 1)
    assert ports['valid'].dtype == np.int32 and data.particle_valid.dtype == np.bool_
    assert ports['grid_momentum'].shape == (128, 2, 24, 3)
    with pytest.raises(ValueError, match='Cartesian'):
        plan.store(state.P2G_LOCAL, data, (data.grid_mass, data.grid_momentum))


def test_no_particle_slots(dtype):
    plan = state.build(_model(0, neighbors=0), 7, dtype)
    grid = _run(plan, plan.create(), state.P2G, mpm_particle_grid.run, origin=[0, 0, 0], spacing=1)
    assert_array_equal(grid.grid_mass, np.zeros((7, 24), dtype), strict=True)
    result = _run(plan, grid, state.G2P, mpm_grid_to_particle)
    assert result.particle_velocity_new.shape == (7, 0, 3)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('occupied', [False, True])
def test_transfer(nenv, occupied, dtype):
    plan = state.build(_model(), nenv, dtype)
    speed = np.arange(nenv, dtype=dtype) + 1
    positions = np.full((nenv, 3, 3), [1, 1, 2], dtype)
    velocity = np.full_like(positions, [0, 2, -1])
    velocity[:, 0, 0] = speed + 2
    velocity[:, 1, 0] = speed
    valid = np.full((nenv, 3), [occupied, occupied, False], bool)
    indices = np.full((nenv, 3, 2), [18, -1], np.int32)
    indices[:, 2] = 999
    data = plan.load(dict(particle_position=positions, particle_velocity=velocity, particle_valid=valid,
                          particle_mass=np.full((nenv, 3), [2, 2, 100], dtype), node_index=indices,
                          neighbor_valid=np.full(indices.shape, [True, False], bool),
                          weight=np.ones(indices.shape, dtype)))
    grid = _run(plan, data, state.P2G, mpm_particle_grid.run, origin=[0, 0, 0], spacing=1)
    mass = np.zeros((nenv, 24), dtype)
    momentum = np.zeros((nenv, 24, 3), dtype)
    expected = np.zeros_like(positions)
    if occupied:
        mass[:, 18] = 4
        momentum[:, 18] = [0, 8, -4]
        momentum[:, 18, 0] = 4 * (speed + 1)
        expected[:, :2] = [0, 2, -1]
        expected[:, :2, 0] = speed[:, None] + 1
    assert_array_equal(grid.grid_mass, mass, strict=True)
    assert_array_equal(grid.grid_momentum, momentum, strict=True)
    grid = _run(plan, grid, state.UPDATE, mpm_grid_update, gravity=[0, 0, 0], dt=0.25)
    recovered = _run(plan, grid, state.G2P, mpm_grid_to_particle)
    assert_array_equal(recovered.particle_velocity_new, expected, strict=True)
    assert_array_equal(recovered.particle_velocity, velocity, strict=True)
    dt = (speed % 4) / 8
    advanced = _run(plan, recovered, state.ADVECT, mpm_particle_advection, dt=dt)
    assert_array_equal(advanced.particle_position, positions + dt[:, None, None] * expected, strict=True)
    if occupied:
        grid.node_index[0, 0, 0] = 24
        with pytest.raises(IndexError):
            _run(plan, grid, state.G2P, mpm_grid_to_particle)


def test_materials(dtype):
    plan = state.build(_model(1), 7, dtype)
    scale = np.arange(1, 8, dtype=dtype)[:, None]
    identity = np.broadcast_to(np.eye(3, dtype=dtype), (7, 1, 3, 3))
    batch = plan.load(dict(particle_valid=np.ones((7, 1), bool), particle_mass=scale,
                           deformation_gradient=identity, volume_ratio=np.full((7, 1), 0.5, dtype),
                           reference_volume=scale, bulk_modulus=scale, shear_modulus=scale,
                           node_index=np.full((7, 1, 2), [23, -1], np.int32),
                           neighbor_valid=np.full((7, 1, 2), [True, False], bool)))
    batch.weight_gradient[:, 0, 0, 0] = 1
    batch.grid_velocity[:, 23, 0] = 2
    dt = scale[:, 0] / 8
    elastic = _run(plan, batch, state.ELASTIC, mpm_stress_scatter)
    assert_array_equal(elastic.material_valid, True)
    assert_array_equal(elastic.grid_force, 0)
    deformed = _run(plan, batch, state.DEFORM, mpm_deformation_update, dt=dt)
    assert_array_equal(deformed.volume_ratio[:, 0], 1 + 2 * dt, strict=True)
    assert_array_equal(deformed.deformation_gradient[:, 0, 0, 0], 1 + 2 * dt, strict=True)
    fluid = _run(plan, batch, state.FLUID, mpm_fluid_stress, dt=0)
    assert_array_equal(fluid.pressure, scale / 2, strict=True)
    assert_array_equal(fluid.volume, scale / 2, strict=True)
    assert_array_equal(fluid.abnormal, False)


def test_quadratic(dtype):
    plan = state.build(_model(1, '3 4 5', 27), 7, dtype)
    data = plan.load(dict(particle_valid=np.ones((7, 1), bool), particle_mass=np.ones((7, 1), dtype),
                          particle_position=np.ones((7, 1, 3), dtype), particle_velocity=np.full((7, 1, 3), 2, dtype)))
    result = _run(plan, data, state.QUADRATIC, mpm_quadratic_transfer.run, origin=[0, 0, 0], spacing=1, dt=0.25)
    assert_array_equal(result.node_index[:, 0, 13], 26)
    assert_array_equal(result.neighbor_valid, True)
    assert_array_equal(result.grid_mass[:, 26], 27 / 64)
    assert_array_equal(result.particle_velocity_new, 2)
    assert_array_equal(result.particle_position, 1.5)


def test_affine_boundary_and_commit(dtype):
    plan = state.build(_model(1, planes=1), 7, dtype)
    data = plan.load(dict(particle_valid=np.ones((7, 1), bool), particle_mass=np.ones((7, 1), dtype),
                          particle_velocity=np.full((7, 1, 3), [-2, 1, 0], dtype), enabled=np.ones((7, 1), bool),
                          normal=np.full((7, 1, 3), [1, 0, 0], dtype),
                          deformation_gradient=np.broadcast_to(np.eye(3, dtype=dtype), (7, 1, 3, 3))))
    geometry = dict(origin=[0, 0, 0], spacing=1)
    grid = _run(plan, data, state.AFFINE_P2G, mpm_affine_transfer.particle_to_grid, **geometry)
    wall = _run(plan, grid, state.BOUNDARY, mpm_grid_boundary)
    assert_array_equal(wall.reaction[:, 0, 0], -2)
    gathered = _run(plan, wall, state.AFFINE_G2P, mpm_affine_transfer.grid_to_particle, **geometry)
    assert_array_equal(gathered.particle_velocity_new, np.full((7, 1, 3), [0, 1, 0], dtype), strict=True)
    assert_array_equal(gathered.affine, 0)
    step = _run(plan, data, state.ELASTIC_STEP, mpm_elastic_step, **geometry, dt=0.25, gravity=[0, 0, 0])
    assert_array_equal(step.free_velocity[:, 0, 0], -2)
    assert_array_equal(step.reaction[:, 0, 0], -2)
    committed = plan.begin_step(step)
    assert_array_equal(committed.particle_velocity, np.full((7, 1, 3), [0, 1, 0], dtype), strict=True)
    assert_array_equal(committed.particle_position[:, 0, 1], 0.25)
    assert_array_equal(committed.grid_momentum, 0)
