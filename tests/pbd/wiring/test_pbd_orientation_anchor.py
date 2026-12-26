"""pbd_orientation_anchor as an after term: the normal of face 0-1-2 is turned toward x, out of the scene's plane."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_orientation_anchor
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(nodes=np.array([[0, 1, 2]]), weights=np.tile(np.eye(3), (2, 1, 1, 1)),
                 target_axis=np.tile([1., 0, 0], (2, 1, 1)), compliance=np.zeros((2, 1)),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_orientation_anchor_term():
    check_continued('pbd_orientation_anchor', CONSTANTS)


def test_pbd_orientation_anchor_constants():
    check_missing_constants('pbd_orientation_anchor', CONSTANTS)


@pytest.mark.simulator
def test_pbd_orientation_anchor_simulator():
    check_device(pbd_orientation_anchor.run, CONSTANTS)
