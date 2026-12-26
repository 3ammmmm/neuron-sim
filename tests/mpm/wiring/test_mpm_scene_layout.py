"""Installing a decoded point set as the MPM frame through ``sim.tool``, then stepping it."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_scene_layout import load_mpm_scene
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

POINTS = dict(points=[[0, .25, .25], [.5, .25, 0], [1, .4, .5]], particle_id=[5, 3, 9], material=[2, 1, 2],
              mass=[1, 2, 3], density=[10, 20, 30], origin=[-.5, 0, -.25], spacing=[1, .5, 1],
              particle_velocity=[[0, 0, -1], [.5, 0, 0], [0, .25, 0]])


def test_tool_writes_the_packed_frame():
    sim, state = scene_sim()
    scene = sim.tool('mpm_scene_layout', parameters={'lame_lambda': {1: 4, 2: 6}, 'shear_modulus': {2: 1.5}},
                     **POINTS)
    expected = load_mpm_scene(**POINTS, grid_shape=(3, 2, 2), capacity=3, nenv=2, dtype=np.float32)
    frame = sim.solver('mpm').read()
    for name in (*batch.STATE, 'particle_valid', 'particle_mass', 'reference_volume', 'grid_position'):
        assert_array_equal(frame[name], getattr(expected.data, name))
    assert_array_equal(scene.particle_id, expected.particle_id)
    assert_array_equal(frame['particle_id'], [[3, 5, 9]] * 2)
    assert_array_equal(frame['lame_lambda'], [[4, 6, 6]] * 2)
    assert_array_equal(frame['shear_modulus'], [[0, 1.5, 1.5]] * 2)
    assert_array_equal(frame['bulk_modulus'], 0)
    assert_array_equal(frame['env_id'], state['env_id'])
    assert_array_equal(frame['external_force'], state['external_force'])
    for name in batch.SCRATCH:
        assert not frame[name].any()
    sim.step()
    moved = sim.solver('mpm').read('particle_position')['particle_position']
    assert np.isfinite(moved).all() and not np.array_equal(moved, frame['particle_position'])


def test_unknown_parameter():
    sim, _ = scene_sim()
    with pytest.raises(ValueError, match='density_ratio'):
        sim.tool('mpm_scene_layout', parameters={'density_ratio': {1: 1}}, **POINTS)


def test_tool_writes_the_added_material_index():
    """A frame that carries ``material_id`` receives the dense material index of each slot."""
    sim, _ = scene_sim(terms=(ops.Use('mpm_species_transport', diffusivity=.5, exchange=False),))
    assert 'material_id' in sim.solver('mpm').fields
    scene = sim.tool('mpm_scene_layout', **POINTS)
    assert_array_equal(scene.material_ids, [1, 2])
    assert_array_equal(sim.solver('mpm').read('material_id')['material_id'], [[0, 1, 1]] * 2)
    assert_array_equal(sim.solver('mpm').read('particle_id')['particle_id'], [[3, 5, 9]] * 2)
