"""``Options(transfer=ops.Use('mpm_active_grid', capacity=...))``: PIC on a sparse table of active nodes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _check_commit, _geometry, _rows, _wide_sim, _wide_values

CAPACITY = 24
SHAPE = (3, 2, 2)
MATERIAL = np.array([[0, 1, 0], [1, 1, 0]], np.int32)


def _table(values, material, previous=None, capacity=CAPACITY):
    """The domain stencil of ``values`` and the operator's table on it."""
    domain = ops.reference('mpm_domain_transfer')
    geometry = _geometry(values)
    stencil = _rows(lambda row, rows: domain(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['particle_valid'][rows], *geometry[row], DT),
        ('node_index', 'neighbor_valid', 'weight', 'grid_mass', 'grid_momentum'))
    coord = np.stack(np.unravel_index(stencil['node_index'].clip(min=0), SHAPE), axis=-1)
    table = ops.reference('mpm_active_grid')(
        values['particle_mass'], values['particle_velocity'], material, coord, stencil['weight'],
        values['particle_valid'], stencil['neighbor_valid'], capacity, previous)
    return stencil, table


def _attach(values, capacity=CAPACITY):
    sim = _wide_sim(27)
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()},
                              transfer=ops.Use('mpm_active_grid', capacity=capacity),
                              added={'material_id': MATERIAL.copy()}))
    return sim


def test_mpm_active_grid_step():
    values = _wide_values(27)
    sim = _attach(values)
    sim.step()
    result = sim.solver('mpm').read()
    stencil, table = _table(values, MATERIAL)
    moving = (table.node_index >= 0).any(axis=-1)
    assert moving.any() and table.count.min() > 0
    expected = dict(stencil, particle_velocity_new=table.particle_velocity_new,
                    particle_position=ops.reference('mpm_particle_advection')(
                        values['particle_position'], table.particle_velocity_new, DT, moving))
    _check_commit(result, values, expected, moving, grid=())
    assert_allclose(result['grid_mass'], stencil['grid_mass'], rtol=1e-6)
    assert_allclose(result['grid_momentum'], stencil['grid_momentum'], rtol=1e-6, atol=1e-6)
    assert_array_equal(result['active_key'], table.node_key.astype(np.int32))
    assert_array_equal(result['active_count'], table.count.astype(np.int32))
    assert_array_equal(result['active_revoked'], False)
    assert_array_equal(result['deformation_gradient'], values['deformation_gradient'])

    sim.step()
    second = sim.solver('mpm').read()
    _, following = _table({name: result[name] for name in values}, MATERIAL, previous=table)
    assert_array_equal(second['active_key'], following.node_key.astype(np.int32))
    assert_array_equal(second['active_revoked'], following.revoked)


def test_mpm_active_grid_capacity_refused():
    sim = _attach(_wide_values(27), capacity=1)
    with pytest.raises(ValueError, match='capacity 1 too small'):
        sim.step()
