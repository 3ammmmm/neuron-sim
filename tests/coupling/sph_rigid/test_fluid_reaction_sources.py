"""Independent slot and identity ledgers for the two reaction outputs."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
from neuron_sim.coupling.sph_rigid.fluid_reaction_sources import Contributor, Source, bind_mpm_sources, bind_sph_sources
from neuron_sim.types import Data


def _sph(count=1):
    def batch(values, dtype=np.int64):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    data = SimpleNamespace(
        particle_id=batch([2**40 + 7, 42, 80]), generation=batch([6, 3, 0]),
        valid=batch([1, 1, 1], bool), mass=batch([1, 2, 3], np.float32),
        boundary_valid=batch([1, 0, 1], bool), wall_id=batch([1, -9, 0]),
        boundary_pair=batch([[1, 2], [0, 0], [-8, 70], [2, 0], [0, 1]], np.int32),
        boundary_pair_valid=batch([1, 1, 0, 1, 1], bool),
    )
    return dict(data=data, env_id=np.arange(count) + 300, boundary_id=batch([71, -1, 19]),
                body_id=batch([61, 91]), wall_body_id=batch([0, 1]))


def _grid(count=1, dtype=np.float32):
    xml = '''<mujoco><custom>
        <numeric name="mpm_grid_shape" data="4 3 3"/><numeric name="mpm_nneighbor" data="27"/>
        <numeric name="mpm_nparticle" data="2"/><numeric name="mpm_nplane" data="3"/>
        </custom><worldbody><body/></worldbody></mujoco>'''
    base = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    model = step_extension.with_extensions(base, mpm_rigid_ports.build(base))
    data = launcher.bind_batch(model, Data(count, dtype))
    data.env_id[:] = np.arange(count) + 300
    data.particle_id[:] = [42, 15]
    data.particle_valid[:] = True
    data.particle_mass[:] = [2, 1]
    data.particle_position[:] = [1, 1, 1]
    data.particle_velocity[::2, :, 0] = 1
    data.grid_spacing[:] = 1
    data.dt[:] = 1
    data.rigid_id[:] = [91, 61]
    data.rigid_xquat[..., 0] = 1
    data.fixed[:] = True
    data.inertia[:] = np.eye(3)
    data.body_mass[:] = 1
    data.enabled[:] = True
    data.normal[:] = [0, 1, 0]
    data.boundary_id[:] = [71, 36, 22]
    data.boundary_body_id[:] = [91, 61, 91]
    data.boundary_node[:] = [4, 31, 13]
    data.particle_version[:] = data.response_version[:] = data.grid_version[:] = np.arange(count)
    data.contact_version[:] = np.arange(count) + 1
    return model, mpm_rigid_ports.run_reference(model, data)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_sample_ledger_and_neighbor_replacement(count):
    args = _sph(count)
    data = args['data']
    first = bind_sph_sources(8, **args)
    assert (first.output, first.point, first.quantity) == (('sph_rigid_exchange', 'reaction'), 'boundary_pos', 'force')
    data.boundary_pair[-1, 0] = [0, 2]
    data.generation[-1, 0] = 2**35
    second = bind_sph_sources(9, **args)
    for env in range(count):
        key = ('sph', 300 + env, 71)
        assert first.slots[env] == (
            Source(key, 91, 1, 1, None, (Contributor(2**40 + 7, 0, 1, 6), Contributor(80, 2, 3, 0))),
            None, Source(('sph', 300 + env, 19), 61, 0, 0, None, (Contributor(42, 1, 0, 3),)))
        expected = Contributor(2**40 + 7, 0, 0, 2**35) if env == count - 1 else Contributor(42, 1, 0, 3)
        assert second.slots[env][2].contributors == (expected,)
    with pytest.raises(ValueError):
        second.check(replace(first, motion_version=9))


def test_sample_particle_wall_and_body_reordering():
    args = _sph()
    data = args['data']
    args['boundary_id'][0] = [19, -1, 71]
    args['body_id'][0] = [91, 61]
    data.particle_id[0] = [42, 80, 2**40 + 7]
    data.generation[0] = [3, 0, 6]
    data.boundary_pair[0, [0, 1, 3]] = [[1, 2], [0, 0], [2, 2]]
    result = bind_sph_sources(17, **args)
    assert result.motion_version == 17
    assert result.slots[0] == (
        Source(('sph', 300, 19), 61, 1, 1, None, (Contributor(42, 0, 1, 3),)), None,
        Source(('sph', 300, 71), 91, 0, 0, None, (Contributor(80, 1, 0, 0), Contributor(2**40 + 7, 2, 3, 6))))


@pytest.mark.parametrize('field', ['valid', 'mass', 'boundary_pair_valid', 'boundary_valid'])
def test_empty_samples(field):
    args = _sph()
    getattr(args['data'], field)[:] = 0
    assert bind_sph_sources(0, **args).slots == ((None, None, None),)


def test_zero_pair_capacity():
    args = _sph()
    data = args['data']
    data.boundary_pair = np.empty((1, 0, 2), np.int32)
    data.boundary_pair_valid = np.empty((1, 0), bool)
    assert bind_sph_sources(7, **args).slots == ((None, None, None),)


@pytest.mark.parametrize('pair', [[1, 2], [3, 2], [0, -1]])
def test_duplicate_or_invalid_pair(pair):
    args = _sph()
    args['data'].boundary_pair[0, 1] = pair
    with pytest.raises(ValueError, match='boundary_pair'):
        bind_sph_sources(3, **args)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_grid_migration(count, dtype):
    model, data = _grid(count, dtype)
    epochs = np.arange(count) + 1
    first = bind_mpm_sources(21, data, grid_version=epochs)
    assert (first.output, first.point, first.quantity) == (('mpm_rigid_exchange', 'reaction'), 'point', 'impulse')
    data.contact_version[:] += 1
    moved = mpm_rigid_ports.run_reference(model, data)
    second = bind_mpm_sources(22, moved, grid_version=epochs + 1)
    assert second.grid_version == tuple(epochs + 1)
    assert second.motion_version == 22
    for env in range(count):
        def contact(identity, owner, body, node, link, env_id=300 + env):
            return Source(('mpm', env_id, identity), owner, body, None, node,
                          (Contributor(42, 0, link), Contributor(15, 1, link)))

        left = contact(71, 91, 0, 4, 4)
        center = contact(22, 91, 0, 13, 13)
        assert first.slots[env] == (left, None, center)
        if env % 2:
            assert second.slots[env] == (left, None, center)
        else:
            assert second.slots[env] == (None, contact(36, 61, 1, 31, 22), contact(22, 91, 0, 13, 4))
    with pytest.raises(ValueError):
        second.check(replace(second, slots=first.slots))


def test_one_particle_crosses_cell():
    model, data = _grid()
    data.particle_position[0, 1, 0] = 1
    data.contact_version[:] = 2
    moved = mpm_rigid_ports.run_reference(model, data)
    left, right, center = bind_mpm_sources(14, moved, grid_version=[2]).slots[0]
    assert left.contributors == (Contributor(15, 1, 4),)
    assert right.contributors == (Contributor(42, 0, 22),)
    assert center.contributors == (Contributor(42, 0, 4), Contributor(15, 1, 13))
    with pytest.raises(ValueError, match='grid_version'):
        bind_mpm_sources(14, data, grid_version=[2])


def test_grid_reorder_and_poisoned_inactive_contact():
    _, data = _grid()
    data.enabled[0, 0] = False
    data.boundary_id[0] = [-7, 71, 22]
    data.boundary_node[0] = [999, 4, 13]
    data.boundary_body_id[0] = [-1, 91, 91]
    data.rigid_id[0] = [61, 91]
    data.particle_id[0] = [15, 42]
    result = bind_mpm_sources(3, data, grid_version=[1])
    assert result.slots[0][0] is None
    assert result.slots[0][1] == Source(('mpm', 300, 71), 91, 1, None, 4,
                                        (Contributor(15, 0, 4), Contributor(42, 1, 4)))


@pytest.mark.parametrize('field', ['neighbor_valid', 'weight', 'particle_mass', 'particle_valid', 'grid_mass'])
def test_stale_grid_residue_is_not_a_source(field):
    _, data = _grid()
    data.reaction[:] = 100
    data.grid_mass[0, 31] = 100
    getattr(data, field)[:] = 0
    assert bind_mpm_sources(2, data, grid_version=[1]).slots == ((None, None, None),)


@pytest.mark.parametrize('field', ['grid_version', 'contact_version', 'response_version', 'particle_version'])
def test_stale_tail_version(field):
    _, data = _grid(7)
    getattr(data, field)[-1] = 1
    with pytest.raises(ValueError, match=field):
        bind_mpm_sources(5, data, grid_version=np.arange(1, 8))


@pytest.mark.parametrize(('field', 'value'), [('boundary_node', 13), ('boundary_id', 22), ('rigid_id', 61),
                                             ('particle_id', 15), ('boundary_body_id', 0), ('boundary_node', 36)])
def test_invalid_grid_identity(field, value):
    _, data = _grid()
    getattr(data, field)[0, 0] = value
    with pytest.raises(ValueError, match=field):
        bind_mpm_sources(2, data, grid_version=[1])


def test_duplicate_node_link():
    _, data = _grid()
    data.node_index[0, 1, 0] = 4
    with pytest.raises(ValueError, match='duplicate'):
        bind_mpm_sources(1, data, grid_version=[1])


@pytest.mark.parametrize('off', ['sph', 'mpm', None])
def test_shared_body_distinct_outputs(off):
    args = _sph()
    _, data = _grid()
    args['data'].boundary_valid[:] = off != 'sph'
    args['data'].boundary_valid[:, 1] = False
    data.enabled[:] = off != 'mpm'
    sph = bind_sph_sources(12, **args)
    mpm = bind_mpm_sources(12, data, grid_version=[1])
    ledger = [(source.source_id, source.body_id, block.output, slot) for block in (sph, mpm)
              for slot, source in enumerate(block.slots[0]) if source is not None]
    expected = [(('sph', 300, 71), 91, ('sph_rigid_exchange', 'reaction'), 0),
                (('sph', 300, 19), 61, ('sph_rigid_exchange', 'reaction'), 2),
                (('mpm', 300, 71), 91, ('mpm_rigid_exchange', 'reaction'), 0),
                (('mpm', 300, 22), 91, ('mpm_rigid_exchange', 'reaction'), 2)]
    assert ledger == [entry for entry in expected if entry[0][0] != off]
    with pytest.raises(ValueError):
        mpm.check(replace(mpm, output=sph.output))
    with pytest.raises(ValueError):
        sph.check(replace(sph, slots=sph.slots * 2))
