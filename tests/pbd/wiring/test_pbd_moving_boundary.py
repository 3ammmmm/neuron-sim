"""pbd_moving_boundary as an after term: a plane at y = 1, rising at half a unit per second, pushes node 1.

Node 3 lies above the plane and is left alone.
"""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_moving_boundary
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(nodes=np.array([1, 3]), plane_point=np.tile([0., 1, 0], (2, 2, 1)),
                 normal=np.tile([0., 1, 0], (2, 2, 1)), plane_velocity=np.tile([0., .5, 0], (2, 2, 1)),
                 compliance=np.zeros((2, 2)), friction=np.full((2, 2), .5), constraint_valid=np.ones((2, 2), bool),
                 iterations=2)


def test_pbd_moving_boundary_term():
    check_continued('pbd_moving_boundary', CONSTANTS)


def test_pbd_moving_boundary_constants():
    check_missing_constants('pbd_moving_boundary', CONSTANTS)


@pytest.mark.simulator
def test_pbd_moving_boundary_simulator():
    check_device(pbd_moving_boundary.run, CONSTANTS)
