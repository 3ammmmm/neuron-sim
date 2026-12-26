"""Real MPM/rigid exchange batches with independent identity and invalidation expectations."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports as ports
from neuron_sim.coupling.mpm_rigid import mpm_rigid_restore as recovery
from neuron_sim.types import Data

PARTICLES = 'particle_position particle_velocity deformation_gradient affine volume_ratio plastic_ratio'.split()
BODIES = 'rigid_xpos rigid_xquat body_velocity omega'.split()
TEMP = '''grid_position grid_mass grid_momentum grid_force free_velocity grid_velocity impulse reaction
          body_impulse angular_impulse particle_velocity_new node_index neighbor_valid weight weight_gradient
          slot_force velocity_gradient piola tau stress volume pressure material_valid deformation_valid
          flipped abnormal enabled point normal wall_velocity distance friction'''.split()


def _batch(count=1, dtype=np.float32, shape='4 3 5', fibers=False, planes=2):
    extra = '''<numeric name="mpm_ngroup" data="2"/>
               <numeric name="mpm_fiber_materials" data="1 0 0 0 1 2"/>''' if fibers else ''
    xml = f'''<mujoco><custom><numeric name="mpm_grid_shape" data="{shape}"/>
        <numeric name="mpm_nparticle" data="3"/><numeric name="mpm_nneighbor" data="27"/>
        <numeric name="mpm_nplane" data="{planes}"/>{extra}</custom>
        <worldbody><body/></worldbody></mujoco>'''
    base = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    model = step_extension.with_extensions(base, ports.build(base))
    data = launcher.bind_batch(model, Data(count, dtype))
    data.env_id[:] = np.arange(count) + 30
    data.particle_id[:] = [17, 4, 9]
    data.particle_valid[:] = True
    data.particle_mass[:] = [1, 2, 3]
    data.particle_position[:] = [1, 1, 2]
    data.rigid_id[:] = [81, 22]
    data.rigid_xquat[..., 0] = 1
    data.fixed[:] = True
    data.body_mass[:] = 2
    data.inertia[:] = np.eye(3)
    data.grid_spacing[:] = 1
    data.dt[:] = 1 / 16
    data.grid_version[:] = data.response_version[:] = data.particle_version[:] = np.arange(count) + 5
    data.contact_version[:] = data.particle_version + 1
    if planes:
        data.enabled[:] = True
        data.boundary_id[:] = [73, 15]
        data.boundary_body_id[:] = [22, 81]
        data.boundary_node[:] = [22, 23]
        data.point[:] = [1, 1, 2]
        data.distance[:] = 0.25
        data.normal[..., 1] = 1
    if fibers:
        data.group_id[:] = [8, 2]
        data.material_slot[:] = 0
        data.reference_direction[..., 0] = 1
    return model, data


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_identity_permutations(count, dtype):
    old, source = _batch(count, dtype)
    model, target = _batch(count, dtype)
    target.env_id[:] = source.env_id[::-1]
    target.particle_id[:] = [9, 17, 4]
    target.rigid_id[:] = [22, 81]
    for offset, name in enumerate(PARTICLES + BODIES):
        value = getattr(source, name)
        value[:] = np.arange(value.size).reshape(value.shape) + 10000 * offset
    result = recovery.restore(old, source, model, target)
    for name in PARTICLES + BODIES:
        order = [2, 0, 1] if name in PARTICLES else [1, 0]
        assert_array_equal(getattr(result, name), getattr(source, name)[::-1, order])
    for name in ('particle_version', 'grid_version', 'response_version'):
        assert_array_equal(getattr(result, name), np.arange(count)[::-1] + 5)
    for name in ('particle_mass', 'particle_id', 'rigid_id', 'boundary_body_id', 'env_id'):
        assert_array_equal(getattr(result, name), getattr(target, name))


def test_new_and_inactive_particles_and_replaced_body():
    model, source = _batch()
    source.particle_velocity[0, :, 0] = [40, 50, 60]
    source.body_velocity[0, :, 0] = [10, 20]
    source.particle_valid[0, 2] = False
    target = launcher.bind_batch(model, Data(1, np.float32))
    target.env_id[:] = 30
    target.grid_spacing[:] = 1
    target.particle_valid[:] = True
    target.particle_id[:] = [9, 18, 4]
    target.particle_velocity[:] = -2
    target.rigid_id[:] = [22, 7]
    target.body_velocity[:] = -3
    result = recovery.restore(model, source, model, target)
    assert_array_equal(result.particle_velocity[0, :, 0], [-2, -2, 50])
    assert_array_equal(result.body_velocity[0, :, 0], [20, -3])


def test_fiber_identity_is_local_to_particle():
    old, source = _batch(fibers=True)
    model, target = _batch(fibers=True)
    target.particle_id[:] = [4, 9, 17]
    target.group_id[:] = [[2, 8], [8, 2], [7, 8]]
    source.stretch[:] = [[1, 2], [3, 4], [5, 6]]
    source.activation[:] = source.stretch / 8
    source.current_direction[..., 2] = source.stretch
    result = recovery.restore(old, source, model, target)
    expected = np.array([[[4, 3], [5, 6], [0, 1]]])
    assert_array_equal(result.stretch, expected)
    assert_array_equal(result.activation, expected / 8)
    assert_array_equal(result.current_direction[..., 2], expected)


@pytest.mark.parametrize('shape,change', [('5 3 4', None), ('4 4 5', None), ('4 3 5', 'grid_origin'),
                                          ('4 3 5', 'grid_spacing'), ('4 3 5', None)])
def test_grid_and_contact_invalidation(shape, change):
    old, source = _batch()
    model, target = _batch(shape=shape)
    if change:
        getattr(target, change)[0, 1] += 1
    for name in TEMP:
        getattr(source, name).fill(11)
        getattr(target, name).fill(13)
    target.external_force[:] = 7
    source.volume_ratio[:] = 3
    row, = recovery.build(old, source, model, target)
    assert row.same_grid == (shape == '4 3 5' and change is None)
    result = recovery.restore(old, source, model, target)
    for name in TEMP:
        assert_array_equal(getattr(result, name), 0, err_msg=name)
    assert_array_equal(result.contact_version, -1)
    assert_array_equal(result.boundary_node, -1)
    assert_array_equal(result.external_force, 7)
    assert_array_equal(result.volume_ratio, 3)
    for name in ('grid_origin', 'grid_spacing'):
        assert_array_equal(getattr(result, name), getattr(target, name))


def test_rebound_and_removed_boundaries_have_no_history():
    old, source = _batch()
    model, target = _batch()
    target.boundary_body_id[:] = [81, 81]
    target.boundary_id[:] = [73, 19]
    source.reaction[:] = 8
    row, = recovery.build(old, source, model, target)
    assert row.replaced_boundaries == (15, 19, 73)
    result = recovery.restore(old, source, model, target)
    assert_array_equal(result.boundary_body_id, [[81, 81]])
    assert_array_equal(result.boundary_id, [[73, 19]])
    assert_array_equal(result.enabled, False)
    assert_array_equal(result.reaction, 0)


def test_partial_repeat_and_storage_isolation():
    old, source = _batch(2)
    model, target = _batch(3)
    target.env_id[:] = [31, 32, 30]
    source.volume_ratio[:] = 8
    target.grid_mass[:] = 12
    target.rigid_id[1] = -1
    first = recovery.restore(old, source, model, target, env_ids=[31])
    second = recovery.restore(old, source, model, first, env_ids=[31])
    assert_array_equal(second.volume_ratio[0], 8)
    assert_array_equal(second.grid_mass[0], 0)
    for spec in ports.build(model).state:
        value = getattr(second, spec.name)
        assert_array_equal(value, getattr(first, spec.name))
        assert_array_equal(value[1:], getattr(target, spec.name)[1:])
        for frame in (source, target, first):
            assert not np.shares_memory(value, getattr(frame, spec.name))
    assert_array_equal(target.grid_mass, 12)


@pytest.mark.parametrize('planes', [0, 2])
def test_next_frame_requires_fresh_contact(planes):
    model, source = _batch(planes=planes)
    source.particle_velocity[..., 1] = -2
    source = ports.run_reference(model, source)
    if planes:
        assert_array_equal(source.body_impulse[0, :, 1], [-12 * 9 / 128, -12 * 27 / 64])
    result = recovery.restore(model, source, model, source)
    with pytest.raises(ValueError, match='stale contact'):
        ports.run_reference(model, result)
    result.contact_version[:] = 7
    advanced = ports.run_reference(model, result)
    assert_array_equal(advanced.particle_version, 7)
    assert_array_equal(advanced.grid_mass.sum(axis=1), 6)
    for name in ('reaction', 'impulse', 'body_impulse', 'angular_impulse'):
        assert_array_equal(getattr(advanced, name), 0)


@pytest.mark.parametrize('name,bad,match', [
    ('env_id', 30, 'env_id'), ('particle_id', 17, 'identity'), ('rigid_id', 81, 'rigid_id'),
    ('boundary_body_id', 1, 'boundary_body_id'), ('boundary_id', 73, 'boundary_id'),
    ('boundary_node', 60, 'boundary_node'), ('grid_spacing', 0, 'geometry'),
    ('grid_origin', np.nan, 'geometry'), ('response_version', 7, 'committed'),
])
def test_invalid_second_row_is_atomic(name, bad, match):
    old, source = _batch(2)
    model, target = _batch(2)
    target.body_impulse[:] = 4
    getattr(source, name).flat[-1] = bad
    with pytest.raises(ValueError, match=match):
        recovery.restore(old, source, model, target)
    assert_array_equal(target.body_impulse, 4)
    assert_array_equal(target.enabled, True)


@pytest.mark.parametrize('selection', [[30, 30], [0], [True], [30.0]])
def test_invalid_selection(selection):
    model, data = _batch()
    with pytest.raises(ValueError, match='env_id'):
        recovery.build(model, data, model, data, env_ids=selection)


def test_empty_selection_keeps_live_contact():
    model, data = _batch()
    result = recovery.restore(model, data, model, data, env_ids=[])
    assert_array_equal(result.enabled, True)
    assert_array_equal(result.boundary_node, [[22, 23]])
    assert_array_equal(result.contact_version, 6)


def test_wrong_owner_even_with_same_flat_extent():
    old, source = _batch()
    model, target = _batch(shape='3 4 5')
    with pytest.raises(ValueError, match='belong'):
        recovery.build(old, source, old, target)
    with pytest.raises(ValueError, match='grid_mass'):
        recovery.build(old, source, model, target.replace(grid_mass=target.grid_mass.reshape(1, 3, 4, 5)))


def test_republished_contact_uses_new_owner_not_old_address():
    old, source = _batch()
    model, target = _batch()
    source.particle_velocity[..., 1] = -2
    source.neighbor_valid[:] = True
    source.node_index[:] = 1000
    target.boundary_body_id[:] = [81, 22]
    result = recovery.restore(old, source, model, target)
    assert_array_equal(result.neighbor_valid, False)
    result.contact_version[:] = 6
    result.enabled[0, 0] = True
    result.boundary_node[0, 0] = 23
    result.point[0, 0] = [1, 1, 3]
    result.normal[0, 0] = [0, 1, 0]
    result.distance[0, 0] = 0.25
    advanced = ports.run_reference(model, result)
    assert_array_equal(advanced.body_impulse[0, :, 1], [-12 * 9 / 128, 0])
    assert_array_equal(advanced.impulse[0, 22], 0)
