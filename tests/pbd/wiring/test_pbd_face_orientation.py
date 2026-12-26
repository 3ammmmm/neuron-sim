"""pbd_face_orientation as an after term: faces 0-1-2 and 2-1-3 held above signed areas they do not reach."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(reference_normal=np.tile([0., 0., 1.], (2, 2, 1)), min_area=np.tile([2.5, 7.], (2, 1)),
                 compliance=np.full((2, 2), 1e-3), triangles=np.array([[0, 1, 2], [2, 1, 3]]),
                 constraint_valid=np.ones((2, 2), bool), iterations=2)


def test_pbd_face_orientation_term():
    check_continued('pbd_face_orientation', CONSTANTS)


def test_pbd_face_orientation_constants():
    check_missing_constants('pbd_face_orientation', CONSTANTS)
