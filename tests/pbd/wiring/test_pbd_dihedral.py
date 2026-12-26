"""pbd_dihedral as an after term: the flat hinge 1-2 between faces 1-2-0 and 2-1-3 bent toward 0.5 rad."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(rest_angle=np.full((2, 1), .5), hinges=np.array([[1, 2, 0, 3]]),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_dihedral_term():
    check_continued('pbd_dihedral', CONSTANTS)


def test_pbd_dihedral_constants():
    check_missing_constants('pbd_dihedral', CONSTANTS)
