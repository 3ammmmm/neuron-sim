"""The ``after`` term ``sph_moving_wall_heat`` against the operator on the frame the step left."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud, stepped
from tests.sph.wiring.test_sph_wall_heat import WALL_TEMPERATURE, WALLS, walled

CONSTANTS = dict(heat_capacity=2., rest_density=1., wall_capacity=4., wall_conductivity=.5, wall_fixed=False,
                 iterations=4)


def test_moving_wall_heat_after_step():
    sim, plain = stepped(ns.ops.Use('sph_moving_wall_heat', **CONSTANTS), data=walled(), config=WALLS,
                         wall_temperature=WALL_TEMPERATURE)
    fields = frame(plain)
    walls = plain.solver('sph').read('dt', 'boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id')
    volume = np.where(fields['active'], fields['mass'] / np.where(fields['active'], fields['density'], 1), 0)
    expected = ops.reference('sph_moving_wall_heat')(
        fields['pos'], fields['temperature'], np.full((2, 4), 2., np.float32), volume.astype(np.float32),
        fields['active'], walls['boundary_pos'], walls['boundary_mass'], walls['boundary_valid'], walls['wall_id'],
        WALL_TEMPERATURE, np.full((2, 1), 4., np.float32), np.full((2, 1), .5, np.float32), np.zeros((2, 1), bool),
        np.ones((2, 1), bool), walls['dt'], fields['support'][0], 4)
    assert not np.array_equal(expected['temperature'], fields['temperature'])
    assert not np.array_equal(expected['wall_temperature'], WALL_TEMPERATURE)
    actual = sim.solver('sph').read('temperature', 'wall_temperature', 'wall_external_heat')
    assert_array_equal(actual['temperature'], expected['temperature'])
    assert_array_equal(actual['wall_temperature'], expected['wall_temperature'])
    assert_array_equal(actual['wall_external_heat'], np.zeros((2, 1), np.float32))


def test_moving_wall_heat_needs_wall_samples():
    sim = ns.Sim(XML, 2, device='reference')
    sim.attach(ns.sph.Options(CONFIG, cloud(), terms=(ns.ops.Use('sph_moving_wall_heat', **CONSTANTS),),
                              wall_temperature=np.zeros((2, 0), np.float32)))
    with pytest.raises(ValueError, match='wall samples'):
        sim.step()
