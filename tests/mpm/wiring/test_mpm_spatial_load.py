"""``Options(force_terms=(ops.Use('mpm_spatial_load', ...),))``: body forces in a box."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _elastic_force, _run, _values

REGION = dict(
    center=np.array([[.5, .25, .25]], np.float32), half_extent=np.full((1, 3), 10, np.float32),
    region_velocity=np.zeros((1, 3), np.float32), acceleration=np.array([[0, 0, 2]], np.float32),
    gradient=np.array([[[0, 0, 0], [0, 0, 0], [1, 0, 0]]], np.float32), region_material=np.array([-1], np.int32),
    enabled=np.array([True]))


def test_mpm_spatial_load_term():
    values = _values()
    result = _run(values, force_terms=(ops.Use('mpm_spatial_load', **REGION),))
    nenv = len(values['particle_mass'])
    tables = {name: np.ascontiguousarray(np.broadcast_to(value, (nenv, *value.shape)))
              for name, value in REGION.items()}
    _, load, _, _, _ = ops.reference('mpm_spatial_load')(
        values['particle_position'], values['particle_mass'], np.zeros(values['particle_mass'].shape, np.int32),
        _active(result), result['node_index'], result['weight'], result['neighbor_valid'], result['grid_momentum'],
        tables['center'], tables['half_extent'], tables['region_velocity'], tables['acceleration'],
        tables['gradient'], tables['region_material'], tables['enabled'], 0, DT)
    assert np.any(load != 0)
    assert_allclose(result['grid_force'], _elastic_force(values, result) + load, rtol=1e-6, atol=0)


def test_mpm_spatial_load_reads_material_attached_by_a_term():
    """``material_id`` attached only for an after term still selects the region's material."""
    values = _values()
    nenv = len(values['particle_mass'])
    material = np.array([[0, 1, 0]] * nenv, np.int32)
    fraction = np.array([[.2, .6, .4]] * nenv, np.float32)
    region = {**REGION, 'region_material': np.array([1], np.int32)}
    result = _run(values, force_terms=(ops.Use('mpm_spatial_load', **region),),
                  terms=(ops.Use('mpm_species_transport', diffusivity=.5, exchange=True),),
                  added={'material_id': material.copy(), 'species_fraction': fraction.copy()})
    tables = {name: np.ascontiguousarray(np.broadcast_to(value, (nenv, *value.shape)))
              for name, value in region.items()}
    _, load, _, _, _ = ops.reference('mpm_spatial_load')(
        values['particle_position'], values['particle_mass'], material, _active(result), result['node_index'],
        result['weight'], result['neighbor_valid'], result['grid_momentum'], tables['center'],
        tables['half_extent'], tables['region_velocity'], tables['acceleration'], tables['gradient'],
        tables['region_material'], tables['enabled'], 0, DT)
    assert np.any(load != 0)
    assert_allclose(result['grid_force'], _elastic_force(values, result) + load, rtol=1e-6, atol=0)
