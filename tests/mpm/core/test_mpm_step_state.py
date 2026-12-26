"""MPM step ports against real batch, elastic and fiber frames."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core import mpm_step_state as step
from neuron_sim.mpm.core.mpm_batch_state import reference as batch
from neuron_sim.mpm.core.mpm_batch_state import static as base
from neuron_sim.mpm.core.mpm_fiber_batch import reference as fibers
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core.mpm_state_layout import ELASTIC_STEP
from neuron_sim.mpm.material.mpm_elastic_step.reference import mpm_elastic_step
from neuron_sim.runtime import layout, loader


def model(groups=None, rows=False, particles=2, grid='2 3 4', neighbors=8, planes=0):
    numbers = dict(nparticle=particles, grid_shape=grid, nneighbor=neighbors, nplane=planes)
    if groups is not None:
        numbers['ngroup'] = groups
    if rows:
        numbers['fiber_materials'] = '1 0 0 1 1 4 0 1 0 0.5 1 8'
    xml = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in numbers.items())
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco><custom>{xml}</custom></mujoco>'))


def frame(plan, data):
    return {name: getattr(data, name) for name in plan.exchange}


def labels(plan):
    return {name: tensor.axes for name, tensor in plan.exchange.items()}


@pytest.mark.parametrize('nenv,active', [(1, False), (7, True), (129, True)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_elastic_exchange(nenv, active, dtype):
    source = model()
    plan = batch.build(source, nenv, dtype)
    ports = step.build(source, nenv, dtype)
    assert ports.binding is step.BINDING and ports.materials is None
    assert ports.binding.reads == ('env_id', 'particle_id', *base.READ_ONLY, *base.STATE)
    assert ports.binding.writes == base.STATE + base.SCRATCH
    assert set(ELASTIC_STEP.binding.reads) <= set(ports.binding.reads)
    assert set(ELASTIC_STEP.binding.writes) <= set(ports.binding.writes)
    axes = dict(labels(plan), env_id=('env',), particle_id=('env', 'particle'))
    ids = dict(env_id=np.arange(nenv, dtype=np.int32) + 20,
               particle_id=np.tile(np.array([31 if active else -1, -1], np.int32), (nenv, 1)))
    valid = ids['particle_id'] >= 0
    mass = np.arange(1, 2 * nenv + 1, dtype=dtype).reshape(nenv, 2)
    data = plan.load(dict(particle_valid=valid, particle_mass=mass, reference_volume=np.ones_like(mass)))
    data.particle_position[:] = [1, 1, 2]
    data.particle_velocity[:] = [0, 0, 1]
    data.plastic_ratio[:] = mass / 4
    data.affine[..., 0, 1] = mass
    ports.validate(frame(plan, data) | ids, axes)
    args = plan.arguments(ELASTIC_STEP, data, origin=[0, 0, 0], spacing=1, gravity=[0, 0, 0], dt=0.25)
    result = mpm_elastic_step(**args)
    committed = plan.store(ELASTIC_STEP, data, result)
    expected = np.zeros((nenv, 24), dtype)
    expected[:, 18] = mass[:, 0] * active
    assert_array_equal(committed.grid_mass, expected)
    assert_array_equal(committed.grid_momentum[..., 2], expected)
    incoming = plan.begin_step(committed)
    ports.validate_exchange(frame(plan, committed) | ids, frame(plan, incoming) | ids, axes)
    assert_array_equal(incoming.particle_position[..., 2], 2 + valid * 0.25)
    assert_array_equal(incoming.affine[..., 0, 1], mass)
    assert_array_equal(incoming.plastic_ratio, mass / 4)
    assert_array_equal(incoming.grid_mass, 0)


@pytest.mark.parametrize('groups,particles,nenv', [(0, 0, 1), (2, 3, 0), (4, 5, 129)])
def test_capacity(groups, particles, nenv):
    source = model(groups, bool(groups), particles, '3 4 5', 27, 2)
    plan = fibers.build(source, nenv, np.float32)
    ports = step.build(source, nenv, np.float32)
    assert ports.fields is fiber.FIELDS and step.FIBER_BINDING is fibers.BINDING
    assert ports.binding.reads == fiber.IDENTITY + base.READ_ONLY + base.STATE + fiber.HISTORY
    assert ports.binding.writes == base.STATE + fiber.HISTORY + base.SCRATCH
    assert ports.read_only == fiber.IDENTITY + base.READ_ONLY
    assert ports.history == base.STATE + fiber.HISTORY
    assert set(step.GRID) == {'grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity', 'free_velocity', 'impulse'}
    assert not set(step.GRID).intersection(ports.history)
    assert ports.ngroup == groups and not ports.materials.flags.writeable
    assert ports.shapes['weight_gradient'] == (nenv, particles, 27, 3)
    assert ports.shapes['group_id'] == (nenv, particles, groups)
    assert ports.shapes['grid_momentum'] == (nenv, 60, 3)
    assert ports.shapes['reaction'] == (nenv, 2, 3)
    for spec in ports.fields:
        assert layout.tile_shape(spec, source, 2) == (128, 2, *plan.exchange[spec.name].shape[1:])
    ports.validate(frame(plan, plan.create()), labels(plan))


def fiber_case(dtype=np.float32):
    source = model(2, True)
    plan = fibers.build(source, 2, dtype)
    slots = np.tile(np.array([0, 1], np.int32), (2, 2, 1))
    topology = dict(env_id=np.array([44, 18], np.int32), particle_id=np.array([[9, 4], [9, 4]], np.int32),
                    particle_valid=np.ones((2, 2), bool), group_id=slots + 7, material_slot=slots)
    volume = np.arange(1, 5, dtype=dtype).reshape(2, 2)
    data = plan.load(dict(topology, reference_volume=volume, lame_lambda=volume + 1))
    data.deformation_gradient[:] = np.diag([2, 3, 1])
    data.plastic_ratio[:] = volume / 8
    data.neighbor_valid[..., 0] = True
    data.node_index[..., 0] = 23
    data.weight_gradient[..., 0, :] = [1, 0, 0]
    committed = fibers.run(source, data)
    target = {name: np.flip(value) for name, value in topology.items()}
    target['material_slot'] = slots
    moved = plan.migrate(committed, target)
    return step.build(source, 2, dtype), labels(plan), frame(plan, committed), frame(plan, moved)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rebind_material_and_move_all_slots(dtype):
    ports, axes, old, new = fiber_case(dtype)
    ports.validate_exchange(old, new, axes)
    assert_array_equal(ports.materials[:, 5], [4, 8])
    volume = np.array([[4, 3], [2, 1]], dtype)
    assert_array_equal(new['plastic_ratio'], volume / 8)
    assert_array_equal(new['lame_lambda'], volume + 1)
    assert_array_equal(new['fiber_energy'], volume[..., None] * [8, 2])
    assert_array_equal(new['material_slot'], old['material_slot'])
    assert old['grid_force'].any() and not new['grid_force'].any()


@pytest.mark.parametrize('change', [dict(groups=1), dict(rows=True), dict(groups=-1), dict(grid='2 1 3'),
                                    dict(neighbors=1.5), dict(particles=-1)])
def test_bad_model(change):
    with pytest.raises(ValueError, match='mpm_'):
        step.build(model(**change), 1)


@pytest.mark.parametrize('name', ['particle_id', 'grid_mass', 'plastic_ratio', 'activation'])
def test_missing(name):
    ports, axes, values, _ = fiber_case()
    del values[name]
    with pytest.raises(ValueError, match='missing'):
        ports.validate(values, axes)


@pytest.mark.parametrize('name,slot,value', [
    ('particle_id', (0, 0), 4), ('particle_id', (0, 0), -1), ('env_id', 1, 44),
    ('group_id', (0, 0, 1), 7), ('particle_valid', (0, 1), False), ('material_slot', (0, 0, 0), 2),
    ('group_id', (0, 0, 0), -1), ('node_index', (0, 0, 0), 24),
])
def test_invalid_reference(name, slot, value):
    ports, axes, values, _ = fiber_case()
    values[name] = values[name].copy()
    values[name][slot] = value
    with pytest.raises(ValueError, match='identity|slot|node'):
        ports.validate(values, axes)


@pytest.mark.parametrize('name,left,right', [('affine', 2, 3), ('group_id', 1, 2), ('particle_velocity', 0, 1)])
def test_equal_extent_swap(name, left, right):
    ports, axes, values, _ = fiber_case()
    values[name] = values[name].swapaxes(left, right)
    tags = list(axes[name])
    tags[left], tags[right] = tags[right], tags[left]
    axes[name] = tuple(tags)
    with pytest.raises(ValueError, match=name):
        ports.validate(values, axes)


@pytest.mark.parametrize('name', ['grid_mass', 'activation', 'particle_id', 'weight'])
def test_wrong_capacity(name):
    ports, axes, values, _ = fiber_case()
    values[name] = values[name][:, :-1]
    with pytest.raises(ValueError, match=name):
        ports.validate(values, axes)


def test_integer_identity_not_float():
    ports, axes, values, _ = fiber_case()
    values['particle_id'] = values['particle_id'].astype(np.float32)
    with pytest.raises(TypeError, match='particle_id'):
        ports.validate(values, axes)


@pytest.mark.parametrize('name,other', [('plastic_ratio', 'volume_ratio'), ('affine', 'velocity_gradient'),
                                        ('reference_direction', 'current_direction')])
def test_history_view(name, other):
    ports, axes, values, _ = fiber_case()
    values[name] = values[other][::-1]
    with pytest.raises(ValueError, match='aliased'):
        ports.validate(values, axes)


def test_previous_frame_alias():
    ports, axes, old, new = fiber_case()
    new['activation'] = np.flip(old['activation'])
    with pytest.raises(ValueError, match='aliased'):
        ports.validate_exchange(old, new, axes)


def test_old_history_cannot_become_material_input():
    ports, axes, old, new = fiber_case()
    new['particle_mass'] = old['plastic_ratio']
    with pytest.raises(ValueError, match='aliased'):
        ports.validate_exchange(old, new, axes)


@pytest.mark.parametrize('name', ['grid_mass', 'grid_momentum', 'node_index', 'pressure'])
def test_scratch_is_not_history(name):
    ports, axes, old, new = fiber_case()
    old[name].fill(3)
    new[name] = old[name].copy()
    with pytest.raises(ValueError, match=name):
        ports.validate_exchange(old, new, axes)


@pytest.mark.parametrize('name', ['plastic_ratio', 'fiber_energy'])
def test_slot_is_not_identity(name):
    ports, axes, old, new = fiber_case()
    new[name] = old[name].copy()
    with pytest.raises(ValueError, match=name):
        ports.validate_exchange(old, new, axes)
