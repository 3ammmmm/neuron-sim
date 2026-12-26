"""pbd_surface_slider as a term of the PBD step: node 3 sliding on triangle 0-1-2."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(points=np.array([3]), triangles=np.array([[0, 1, 2]]), adjacency=np.array([[-1, -1, -1]]),
                 compliance=rows([1e-3]), constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(slider_face=rows([0], np.int32), slider_weights=rows([[.5, .25, .25]]))


def test_surface_slider_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_surface_slider', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_surface_slider')(**start(state), **CONSTANTS, face=CARRIED['slider_face'],
                                                 weights=CARRIED['slider_weights'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'slider_face': result.face,
                  'slider_weights': result.weights},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_surface_slider_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_surface_slider', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_surface_slider'), carried=CARRIED)
