"""pbd_hanging_nodes as an after term: the displacement of node 3 tied to the midpoint of edge 1-2.

Displacements are measured from the start positions of the scene.
"""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_hanging_nodes
from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(rest_position=scene(2)['position'], weights=np.full((2, 1, 2), .5), bindings=np.array([[3, 1, 2]]),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_hanging_nodes_term():
    check_continued('pbd_hanging_nodes', CONSTANTS)


def test_pbd_hanging_nodes_constants():
    check_missing_constants('pbd_hanging_nodes', CONSTANTS)


@pytest.mark.simulator
def test_pbd_hanging_nodes_simulator():
    check_device(pbd_hanging_nodes.run, CONSTANTS)
