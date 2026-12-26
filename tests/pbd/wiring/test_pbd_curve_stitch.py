"""pbd_curve_stitch as an after term: the midpoints of polylines 0-1 and 2-3 stitched together."""

import numpy as np

from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(reference_position=scene(2)['position'], curve_a=np.array([0, 1]), curve_b=np.array([2, 3]),
                 coordinate=np.full((2, 1), .5), compliance=np.full((2, 1), 1e-3),
                 constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_curve_stitch_term():
    check_continued('pbd_curve_stitch', CONSTANTS)


def test_pbd_curve_stitch_constants():
    check_missing_constants('pbd_curve_stitch', CONSTANTS)
