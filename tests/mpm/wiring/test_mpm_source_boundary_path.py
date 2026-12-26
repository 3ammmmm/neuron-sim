"""``Options(terms=(ops.Use('mpm_source_boundary_path', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
START = np.array([[0, 0, 0]], np.float32)
VELOCITY = np.array([[.5, 0, 0]], np.float32)
CURVES = dict(knot_temperature=np.array([[250, 400]], np.float32), specific_heat=np.array([[2, 3]], np.float32),
              reference_temperature=np.array([300], np.float32), reference_enthalpy=np.array([600], np.float32))


def test_mpm_source_boundary_path_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 630, 615], np.float32)
    material = np.zeros((2, 3), np.int32)
    term = ops.Use('mpm_source_boundary_path', **CURVES, conductance=.5, substeps=2, start=START, velocity=VELOCITY,
                   radius=(2,), power=(10,), material_mask=[[True]], fixed=False, fixed_temperature=0)
    sim = _sim()
    sim.attach(ns.mpm.Options(state=values, terms=(term,),
                              added={'enthalpy': enthalpy.copy(), 'material_id': material.copy()}))
    sim.step()
    result = sim.solver('mpm').read()
    time = np.asarray(sim.read('time')['time'], np.float32)[:, None, None]
    nodes = result['grid_position'][0].reshape(3, 2, 2, 3)
    origin = nodes[0, 0, 0]
    spacing = np.array([nodes[1, 0, 0, 0], nodes[0, 1, 0, 1], nodes[0, 0, 1, 2]], np.float32) - origin
    assert_array_equal(result['grid_position'][1], result['grid_position'][0])
    expected = ops.reference('mpm_source_boundary_path')(
        result['particle_position'], result['particle_mass'], result['volume'], material, result['particle_valid'],
        enthalpy, result['node_index'], result['weight'], result['neighbor_valid'], *CURVES.values(), GRID_SHAPE, .5,
        np.full(2, DT / 2, np.float32), START + VELOCITY * (time - DT), START + VELOCITY * time,
        np.full((2, 1), 2, np.float32), np.full((2, 1), 10, np.float32), np.ones((2, 1, 1), bool), origin=origin,
        spacing=spacing, fixed=np.zeros((2, 12), bool), fixed_temperature=np.zeros((2, 12), np.float32))
    assert np.any(expected.particle_enthalpy != enthalpy)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
