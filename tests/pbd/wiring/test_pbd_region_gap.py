"""pbd_region_gap as an after term: the gap from node 1 to the centroid of nodes 2 and 3 along y held in [2.5, 4]."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import check_lifted

CONSTANTS = dict(weights=np.tile(np.array([[[[0., 1, 0, 0], [0, 0, 1, 1]]]]), (2, 1, 1, 1)),
                 direction=np.tile([[[0., 1, 0]]], (2, 1, 1)), lower=np.full((2, 1), 2.5), upper=np.full((2, 1), 4.),
                 compliance=np.zeros((2, 1)), iterations=3)


def test_pbd_region_gap_term():
    check_lifted('pbd_region_gap', CONSTANTS)


def test_pbd_region_gap_constants():
    check_missing_constants('pbd_region_gap', CONSTANTS)
