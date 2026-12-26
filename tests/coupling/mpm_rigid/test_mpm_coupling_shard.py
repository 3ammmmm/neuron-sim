"""Stable material labels and closed-form two-node quadratic PIC exchanges."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
from neuron_sim.coupling.mpm_rigid.mpm_coupling_shard import Commit, Shard, migrate_coupling


@pytest.fixture(scope='module')
def model():
    xml = '''<mujoco><custom><numeric name="mpm_nparticle" data="2"/>
        <numeric name="mpm_grid_shape" data="5 4 4"/><numeric name="mpm_nneighbor" data="27"/>
        <numeric name="mpm_nplane" data="2"/></custom><worldbody><body><joint type="slide"/>
        <geom type="sphere" size="0.1"/></body></worldbody></mujoco>'''
    base = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    return step_extension.with_extensions(base, mpm_rigid_ports.build(base))


def _batch(model, envs, dtype=np.float32, *, target=False):
    data = launcher.bind_batch(model, loader.make_data(model, len(envs), dtype))
    data.env_id[:] = envs
    data.particle_valid[:] = True
    data.particle_id[:] = [12, 81] if target else [81, 12]
    data.rigid_id[:] = [9, 41] if target else [41, 9]
    data.boundary_id[:] = [95, 22] if target else [22, 95]
    data.boundary_body_id[:] = 9
    data.boundary_node[:] = -1
    return Shard(data, np.where(data.particle_id == 81, 5, 7).astype(np.int32),
                 np.where(data.boundary_id == 22, 5, 7).astype(np.int32), data.boundary_id + 1000)


def _commit(model, envs=(3,), dtype=np.float32, *, empty=False, enabled=True, moving=False):
    shard = _batch(model, envs, dtype)
    data = shard.data
    data.time[:] = data.env_id / 4
    data.qpos[:, 0] = data.env_id + 10
    data.qvel[:, 0] = -data.env_id
    data.particle_version[:] = data.grid_version[:] = data.response_version[:] = data.env_id
    data.contact_version[:] = data.env_id + 1
    data.dt[:] = 0.5
    data.grid_spacing[:] = 1
    data.particle_position[:] = [[1, 1, 1], [3, 2, 1]]
    data.particle_velocity[:] = [[2, -1, 0], [0, 0, 1]]
    data.particle_mass[:] = [2, 0]
    data.particle_valid[:] = not empty
    data.volume_ratio[:] = data.env_id[:, None] + [11, 23]
    data.deformation_gradient[..., 1, 2] = [4, 8]
    data.lame_lambda[:] = [17, 19]
    data.rigid_xquat[..., 0] = 1
    data.rigid_xpos[..., 0] = data.env_id[:, None] + [20, 30]
    data.body_velocity[:, 0, 2] = data.env_id
    data.body_mass[:] = [4, 8]
    data.inertia[:] = np.eye(3)
    data.fixed[:] = True
    if moving:
        data.fixed[:, 1] = False
        data.rigid_xpos[:, 1] = [1, 1, 1]
    data.enabled[:] = enabled
    data.boundary_node[:] = [21, 22]
    data.normal[..., 1] = 1
    data.point[:] = [1, 1, 1]
    done = mpm_rigid_ports.run_reference(model, data)
    ids = shard.source_id.copy() if enabled else np.full_like(shard.source_id, -1)
    return Commit(replace(shard, data=done), data.env_id + 1, ids)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_material_reference_across_batches(model, dtype, count):
    envs = np.arange(count) + 3
    groups = [envs[::2], envs[1::2]] if count > 1 else [envs]
    sources = [_commit(model, group, dtype) for group in groups]
    targets = [_batch(model, group, dtype, target=True) for group in np.array_split(envs[::-1], min(3, count))]
    restored = migrate_coupling(model, sources, targets)
    assert len(restored) == len(targets)
    for result, target in zip(restored, targets, strict=True):
        shard = result.shard
        data = shard.data
        assert_array_equal(data.env_id, target.data.env_id)
        assert_array_equal(data.qpos[:, 0], data.env_id + 10)
        assert_array_equal(data.qvel[:, 0], -data.env_id)
        assert_array_equal(data.time, data.env_id / 4)
        assert_array_equal(result.consumed_version, data.env_id + 1)
        for row, env in enumerate(data.env_id):
            assert_array_equal(data.rigid_xpos[row, :, 0], [env + 30, env + 20])
            assert_array_equal(data.body_velocity[row, :, 2], [0, env])
            assert_array_equal(data.body_mass[row], [8, 4])
            particles = {int(material): (int(pid), float(volume), float(shear), float(lame))
                         for material, pid, volume, shear, lame in zip(
                             shard.material_id[row], data.particle_id[row], data.volume_ratio[row],
                             data.deformation_gradient[row, :, 1, 2], data.lame_lambda[row], strict=True)}
            assert particles == {5: (81, env + 11, 4, 17), 7: (12, env + 23, 8, 19)}
            walls = {(int(material), int(boundary)): (int(body), int(source), tuple(load))
                     for material, boundary, body, source, load in zip(
                         shard.boundary_material_id[row], data.boundary_id[row], data.boundary_body_id[row],
                         result.consumed_source_id[row], result.consumed_reaction[row], strict=True)}
            assert walls == {(5, 22): (9, 1022, (0, -27 / 32, 0)), (7, 95): (9, 1095, (0, -9 / 64, 0))}
        for name in ('node_index', 'neighbor_valid', 'grid_velocity', 'grid_mass', 'weight', 'reaction',
                     'body_impulse', 'angular_impulse', 'impulse', 'enabled', 'wall_velocity', 'grid_position'):
            assert not getattr(data, name).any(), name
        assert_array_equal(data.boundary_node, -1)
        assert_array_equal(data.contact_version, -1)
        assert not np.shares_memory(data.particle_position, sources[0].shard.data.particle_position)
        assert not np.shares_memory(shard.source_id, target.source_id)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_exchange_after_cell_crossing(model, dtype):
    source = _commit(model, dtype=dtype)
    target = _batch(model, [3], dtype, target=True)
    result, = migrate_coupling(model, [source], [target])
    data = result.shard.data
    speed = 1 - (27 / 64 + 9 / 128)
    assert_array_equal(data.particle_position[0, 1], [2, 1 - speed / 2, 1])
    assert_array_equal(data.particle_velocity[0, 1], [2, -speed, 0])
    with pytest.raises(ValueError, match='contact version'):
        mpm_rigid_ports.run_reference(model, data)
    data.contact_version[:] = 5
    data.enabled[0, 1] = True
    data.boundary_node[0, 1] = 37
    data.normal[0, 1] = [0, 1, 0]
    data.point[0, 1] = [2, 1, 1]
    advanced = mpm_rigid_ports.run_reference(model, data)
    weight = (3 / 4) ** 2 * (3 / 4 - (speed / 2) ** 2)
    load = dtype(-2 * weight * speed)
    assert_array_equal(advanced.grid_mass[0, 37], 2 * weight)
    assert_array_equal(advanced.body_impulse[0], [[0, load, 0], [0, 0, 0]])
    assert_array_equal(advanced.reaction[0], [[0, 0, 0], [0, load, 0]])
    expected = -2 * weight * speed
    error = abs(float(advanced.reaction[0, 1, 1]) - expected)
    assert error <= 16 * np.finfo(dtype).eps * (1 + abs(expected))
    assert_array_equal(advanced.particle_version, 5)
    with pytest.raises(ValueError, match='contact version'):
        mpm_rigid_ports.run_reference(model, advanced)


@pytest.mark.parametrize('enabled', [True, False])
def test_empty_grid_zero_is_not_missing(model, enabled):
    source = _commit(model, empty=True, enabled=enabled)
    target = _batch(model, [3], target=True)
    target.data.particle_valid[:] = False
    result, = migrate_coupling(model, [source], [target])
    assert_array_equal(result.consumed_source_id, [[1095, 1022]] if enabled else [[-1, -1]])
    assert_array_equal(result.consumed_reaction, 0)
    assert_array_equal(result.shard.data.particle_valid, False)


@pytest.mark.parametrize('name', ['particle_version', 'grid_version', 'response_version', 'contact_version',
                                  'consumed_version', 'consumed_source_id', 'reaction'])
def test_no_partial_publish(model, name):
    source = _commit(model, [3, 4])
    targets = [_batch(model, [env], target=True) for env in (3, 4)]
    getattr(source if name.startswith('consumed') else source.shard.data, name)[1] -= 1
    with pytest.raises(ValueError, match='exchange|acknowledgement'):
        migrate_coupling(model, [source], targets)
    assert_array_equal(targets[0].data.particle_position, 0)
    assert_array_equal(targets[0].data.contact_version, 0)


@pytest.mark.parametrize('field', ['node_index', 'boundary_node', 'neighbor_valid', 'grid_mass'])
def test_reject_old_grid_even_when_disabled(model, field):
    target = _batch(model, [3], target=True)
    getattr(target.data, field).flat[-1] = 21
    with pytest.raises(ValueError, match='residual grid'):
        migrate_coupling(model, [_commit(model)], [target])


@pytest.mark.parametrize('field', ['source_id', 'boundary_material_id', 'material_id', 'boundary_body_id',
                                   'boundary_id', 'rigid_id', 'particle_id', 'env_id'])
def test_reject_rebinding(model, field):
    target = _batch(model, [3], target=True)
    values = getattr(target, field, None)
    if values is None:
        values = getattr(target.data, field)
    values.flat[0] = 9 if field == 'rigid_id' else 41
    if field == 'rigid_id':
        values.flat[1] = 9
    with pytest.raises(ValueError, match='binding|duplicate|topology|environment'):
        migrate_coupling(model, [_commit(model)], [target])


def test_duplicate_physical_source_even_with_matching_receipts(model):
    source = _commit(model)
    target = _batch(model, [3], target=True)
    for ids in (source.shard.source_id, source.consumed_source_id, target.source_id):
        ids[:] = 1022
    with pytest.raises(ValueError, match='duplicate'):
        migrate_coupling(model, [source], [target])


def test_duplicate_environment_across_shards(model):
    source = _commit(model)
    with pytest.raises(ValueError, match='duplicate environment'):
        migrate_coupling(model, [source, source], [_batch(model, [3])])


def test_two_moves_do_not_reapply_shared_body_load(model):
    source = _commit(model, moving=True)
    first, = migrate_coupling(model, [source], [_batch(model, [3], target=True)])
    second, = migrate_coupling(model, [first], [_batch(model, [3])])
    assert_array_equal(second.consumed_source_id, [[1022, 1095]])
    assert_array_equal(second.consumed_reaction[0, :, 1], [-27 / 32, -9 / 64])
    velocity = -(27 / 32 + 9 / 64) / 8
    data = second.shard.data
    assert_array_equal(data.body_velocity[0, 1], [0, velocity, 0])
    assert_array_equal(data.rigid_xpos[0, 1], [1, 1 + velocity / 2, 1])
    data.contact_version[:] = 5
    advanced = mpm_rigid_ports.run_reference(model, data)
    assert_array_equal(advanced.body_impulse, 0)
    assert_array_equal(advanced.body_velocity[0, 1], [0, velocity, 0])
    assert_array_equal(advanced.rigid_xpos[0, 1], [1, 1 + velocity, 1])


def test_recovery_rejects_reintroduced_address(model):
    result, = migrate_coupling(model, [_commit(model)], [_batch(model, [3], target=True)])
    result.shard.data.boundary_node[0, 0] = 0
    with pytest.raises(ValueError, match='residual grid'):
        migrate_coupling(model, [result], [_batch(model, [3])])


def test_particle_padding_is_not_a_source(model):
    source = _commit(model, enabled=False)
    source.shard.data.particle_valid[0, 1] = False
    source.shard.data.particle_id[0, 1] = -1
    target = _batch(model, [3], target=True)
    target.data.particle_valid[0, 0] = False
    target.data.particle_id[0, 0] = -1
    result, = migrate_coupling(model, [source], [target])
    assert_array_equal(result.shard.data.particle_position[0], [[0, 0, 0], [2, 0.5, 1]])
    assert_array_equal(result.shard.data.particle_mass, [[0, 2]])
    assert_array_equal(result.consumed_source_id, -1)


def test_withdrawn_boundary_does_not_reclaim_receipt(model):
    source = _commit(model)
    result, = migrate_coupling(model, [source], [_batch(model, [3], target=True)])
    data = result.shard.data
    data.contact_version[:] = 5
    advanced = mpm_rigid_ports.run_reference(model, data)
    stale = Commit(replace(result.shard, data=advanced), np.array([5], np.int32), result.consumed_source_id)
    with pytest.raises(ValueError, match='acknowledgement'):
        migrate_coupling(model, [stale], [_batch(model, [3])])
    current = replace(stale, consumed_source_id=np.full_like(stale.consumed_source_id, -1))
    final, = migrate_coupling(model, [current], [_batch(model, [3])])
    assert_array_equal(final.consumed_reaction, 0)
    assert_array_equal(final.consumed_source_id, -1)
