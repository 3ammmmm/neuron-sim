"""pbd_isometric_bend as an after term: the flat hinge 1-2 pulled toward a rest shape with node 3 lifted."""

import numpy as np

from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

REST = scene(2)['position'].copy()
REST[:, 3, 2] = 1.
CONSTANTS = dict(rest_position=REST, compliance=np.full((2, 1), 1e-3), hinges=np.array([[1, 2, 0, 3]]),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_isometric_bend_term():
    check_continued('pbd_isometric_bend', CONSTANTS)


def test_pbd_isometric_bend_constants():
    check_missing_constants('pbd_isometric_bend', CONSTANTS)
