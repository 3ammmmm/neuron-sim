"""pbd_arc_transmission as an after term: two sections, one belt row: 1 * |0-1| + 0.5 * |1-3-2| held at 3."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(ratio=np.tile([[[1., .5]]], (2, 1, 1)), target=np.full((2, 1), 3.),
                 compliance=np.full((2, 1), 1e-3), paths=(np.array([[0, 1]]), np.array([[1, 3, 2]])),
                 section_valid=np.ones((2, 1, 2), bool), constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_arc_transmission_term():
    check_continued('pbd_arc_transmission', CONSTANTS)


def test_pbd_arc_transmission_constants():
    check_missing_constants('pbd_arc_transmission', CONSTANTS)
