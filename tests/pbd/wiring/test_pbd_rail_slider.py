"""pbd_rail_slider as an after term: node 2 as a bead on the rail 0-1-3."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(weights=np.ones((2, 1, 1)), compliance=np.full((2, 1), 1e-3), material=np.array([[2]]),
                 rails=np.array([[0, 1, 3]]), constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_rail_slider_term():
    check_continued('pbd_rail_slider', CONSTANTS)


def test_pbd_rail_slider_constants():
    check_missing_constants('pbd_rail_slider', CONSTANTS)
