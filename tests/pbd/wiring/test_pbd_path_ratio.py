"""pbd_path_ratio as an after term: length(0-1) - 1 * length(2-3) held at zero."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(ratio=np.ones((2, 1)), offset=np.zeros((2, 1)), compliance=np.full((2, 1), 1e-3),
                 path_a=np.array([[0, 1]]), path_b=np.array([[2, 3]]), constraint_valid=np.ones((2, 1), bool),
                 iterations=3)


def test_pbd_path_ratio_term():
    check_continued('pbd_path_ratio', CONSTANTS)


def test_pbd_path_ratio_constants():
    check_missing_constants('pbd_path_ratio', CONSTANTS)
