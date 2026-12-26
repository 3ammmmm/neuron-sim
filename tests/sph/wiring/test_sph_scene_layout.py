"""``sim.tool('sph_scene_layout', ...)`` against ``load_sph_scene``: the packed points land in the SPH state."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.sph.core.sph_scene_layout import load_sph_scene
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_split_merge import attached


def test_fluid_prefix_and_wall_samples_are_written():
    config = ns.sph.Config(4, 6, nboundary=3, nwall=1)
    sim = attached(config)
    points = np.array([[0., 0., 0.], [0., -.5, 0.], [.3, 0., 0.], [.6, 0., 0.], [.3, -.5, 0.]])
    columns = dict(particle_id=np.array([7, 20, 8, 9, 21]), material_id=0, wall_id=np.array([-1, 0, -1, -1, 0]),
                   mass=np.array([1., .5, 1., 1., .5]), smoothing_length=1.)
    layout, data = sim.tool('sph_scene_layout', points=points, **columns)
    expected_layout, expected_data = load_sph_scene(points, nenv=2, **columns)
    assert layout.nfluid == expected_layout.nfluid == 3
    assert_array_equal(data.pos, expected_data.pos)
    state = sim.solver('sph').read()
    assert_array_equal(state['pos'][:, :3], expected_data.pos[:, :3])
    assert_array_equal(state['valid'], [[True, True, True, False]] * 2)
    assert_array_equal(state['particle_id'][:, :3], [[7, 8, 9]] * 2)
    assert_array_equal(state['mass'][:, :3], 1.)
    assert_array_equal(state['generation'][:, :3], 0)
    assert_array_equal(state['next_id'], np.maximum(ns.sph.state(config, 2).next_id, 10))
    assert_array_equal(state['boundary_pos'][:, :2], expected_data.pos[:, 3:])
    assert_array_equal(state['boundary_mass'][:, :2], .5)
    assert_array_equal(state['boundary_valid'], [[True, True, False]] * 2)
    assert_array_equal(state['wall_id'][:, :2], 0)
    assert not state['boundary_pair_valid'].any()
    sim.step()


def test_declared_term_state_is_written_for_the_new_points():
    """Required term fields come from ``terms`` in point order; the rest start new; vacant slots are zero."""
    config = ns.sph.Config(4, 6)
    sim = ns.Sim(XML, 2, device='reference', dtype=np.float64)
    sim.attach(ns.sph.Options(config, ns.sph.state(config, 2, np.float64), enthalpy=np.full((2, 4), 7.),
                              concentration=np.full((2, 4), .5), conformation=np.full((2, 4, 3, 3), 2.)))
    points = np.array([[.6, 0., 0.], [0., 0., 0.]])
    columns = dict(particle_id=np.array([9, 7]), material_id=0, wall_id=np.array([-1, -1]), mass=1.,
                   smoothing_length=1.)
    with pytest.raises(ValueError, match='concentration, enthalpy'):
        sim.tool('sph_scene_layout', points=points, **columns)
    with pytest.raises(ValueError, match='not declared'):
        sim.tool('sph_scene_layout', points=points, **columns, terms=dict(enthalpy=[1., 2.], concentration=[[0.]] * 2,
                                                                          component_mass=[[1.]] * 2))
    layout, _ = sim.tool('sph_scene_layout', points=points, **columns,
                         terms=dict(enthalpy=[1., 2.], concentration=[[.25], [.75]]))
    state = sim.solver('sph').read('enthalpy', 'concentration', 'cumulative_heat', 'conformation', 'history_material')
    rows = layout.source_index[:2]
    assert_array_equal(state['enthalpy'][:, :2], np.array([1., 2.])[rows][None].repeat(2, 0))
    assert_array_equal(state['concentration'][:, :2, 0], np.array([.25, .75])[rows][None].repeat(2, 0))
    assert_array_equal(state['enthalpy'][:, 2:], 0)
    assert_array_equal(state['cumulative_heat'], 0)
    assert_array_equal(state['conformation'][:, :2], np.broadcast_to(np.eye(3), (2, 2, 3, 3)))
    assert_array_equal(state['conformation'][:, 2:], 0)
    assert_array_equal(state['history_material'], -1)


def test_new_and_vacated_slots_start_with_zero_crossings():
    """A slot that held a particle that crossed the box keeps no count for the new point or when vacated."""
    config = ns.sph.Config(4, 6)
    sim = attached(config)
    solver = sim.solver('sph')
    crossings = solver.read('crossings')['crossings']
    solver.write(crossings=np.full_like(crossings, 2))
    points = np.array([[0., 0., 0.], [.3, 0., 0.]])
    sim.tool('sph_scene_layout', points=points, particle_id=np.array([7, 8]), material_id=0,
             wall_id=np.array([-1, -1]), mass=1., smoothing_length=1.)
    state = solver.read('crossings', 'valid')
    assert state['crossings'].dtype == crossings.dtype
    assert_array_equal(state['valid'], [[True, True, False, False]] * 2)
    assert_array_equal(state['crossings'], 0)
