"""The ``after`` term ``sph_wall_heat`` against the operator on the frame the step left.

Also defines ``WALLS``, ``WALL_TEMPERATURE`` and ``walled``, the wall case ``test_sph_moving_wall_heat``
imports.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import cloud, stepped

WALLS = ns.sph.Config(4, 6, nboundary=2, nwall=1, nboundary_pair=4)
WALL_TEMPERATURE = np.full((2, 1), 350., np.float32)
BOUNDARY = ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id', 'boundary_pair', 'boundary_pair_valid')


def walled():
    """The four-particle cloud with two wall samples of one wall below it, each paired with two particles."""
    data = cloud(WALLS)
    data.boundary_pos[:] = [[.25, .25, 0.], [.75, .75, 0.]]
    data.boundary_mass[:] = 1.
    data.boundary_valid[:] = True
    data.wall_id[:] = 0
    data.boundary_pair[:] = [[0, 0], [1, 0], [2, 1], [3, 1]]
    data.boundary_pair_valid[:] = True
    return data


def test_wall_heat_after_step():
    mode = np.array([[2], [1]])
    constants = dict(heat_capacity=2., rest_density=1., wall_capacity=4., wall_conductivity=.5, wall_mode=mode)
    sim, plain = stepped(ns.ops.Use('sph_wall_heat', **constants), data=walled(), config=WALLS,
                         wall_temperature=WALL_TEMPERATURE)
    fields = frame(plain)
    walls = plain.solver('sph').read('dt', *BOUNDARY)
    volume = np.where(fields['active'], fields['mass'] / np.where(fields['active'], fields['density'], 1), 0)
    expected = ops.reference('sph_wall_heat')(
        fields['pos'], fields['temperature'], np.full((2, 4), 2., np.float32), volume.astype(np.float32),
        fields['active'], walls['boundary_pos'], walls['boundary_mass'], walls['boundary_valid'], walls['wall_id'],
        WALL_TEMPERATURE, np.full((2, 1), 4., np.float32), np.full((2, 1), .5, np.float32), mode,
        np.ones((2, 1), bool), walls['boundary_pair'], walls['boundary_pair_valid'], fields['support'][0],
        walls['dt'], external_heat=np.zeros((2, 1), np.float32))
    assert not np.array_equal(expected['temperature'], fields['temperature'])
    assert expected['wall_temperature'][0, 0] != WALL_TEMPERATURE[0, 0]
    assert expected['external_heat'][1, 0] != 0
    actual = sim.solver('sph').read('temperature', 'wall_temperature', 'wall_external_heat')
    assert_array_equal(actual['temperature'], expected['temperature'])
    assert_array_equal(actual['wall_temperature'], expected['wall_temperature'])
    assert_array_equal(actual['wall_external_heat'], expected['external_heat'])


def test_wall_heat_terms_exclude_each_other():
    terms = (ns.ops.Use('sph_wall_heat', heat_capacity=2., rest_density=1., wall_capacity=4., wall_conductivity=.5,
                        wall_mode=2),
             ns.ops.Use('sph_moving_wall_heat', heat_capacity=2., rest_density=1., wall_capacity=4.,
                        wall_conductivity=.5, wall_fixed=False, iterations=4))
    with pytest.raises(ValueError, match='same state'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(WALLS, walled(), terms=terms,
                                                                 wall_temperature=WALL_TEMPERATURE))
