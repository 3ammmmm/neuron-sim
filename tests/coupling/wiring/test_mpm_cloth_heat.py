"""mpm_cloth_heat on the joined mpm-cloth link, against the operator on the state both topics just advanced to."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.coupling.wiring.test_cloth_pbd_heat import cloth_options
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_sph_heat import joined

FACE = np.array([[0, 1, 2], [0, 3, 1]])
CONSTANTS = dict(face=FACE, specific_heat=2., cloth_capacity=3., conductance=5.)


def test_mpm_cloth_heat():
    plain = joined(cloth_options(nenv=NENV, dt=DT), link=('mpm', 'cloth'))
    heated = joined(cloth_options(nenv=NENV, dt=DT), link=('mpm', 'cloth'),
                    terms=(ops.Use('mpm_cloth_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                     'temperature')
    cloth = plain.solver('cloth').read('position', 'count', 'cloth_temperature')
    mass = frame['particle_mass']
    held = cloth['cloth_temperature']
    present = np.arange(held.shape[1]) < cloth['count'].reshape(-1, 1)
    origin, spacing = grid(frame)
    faces = (NENV, len(FACE))
    expected = ops.reference('mpm_cloth_heat', 'mpm_cloth_heat')(
        frame['particle_position'], mass, np.full(mass.shape, 2, np.float32), frame['temperature'],
        frame['particle_valid'], origin, spacing, GRID_SHAPE, cloth['position'].astype(np.float32),
        np.where(present, 3, 0).astype(np.float32), held.astype(np.float32), FACE, np.ones(faces, bool),
        np.full(faces, 5, np.float32), DT)
    assert_array_equal(heated.solver('mpm').read('temperature')['temperature'], expected.particle_temperature)
    assert_array_equal(heated.solver('cloth').read('cloth_temperature')['cloth_temperature'],
                       expected.cloth_temperature.astype(held.dtype))
