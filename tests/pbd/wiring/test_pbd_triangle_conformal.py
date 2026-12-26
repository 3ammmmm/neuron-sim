"""pbd_triangle_conformal as an after term: face 0-1-2 with a sheared reference, face 2-1-3 with its plane one."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_shear import SHEARED, TRIANGLES

CONSTANTS = dict(reference=SHEARED, compliance=np.full((2, 2, 2), 1e-3), triangles=TRIANGLES,
                 constraint_valid=np.ones((2, 2), bool), iterations=2)


def test_pbd_triangle_conformal_term():
    check_continued('pbd_triangle_conformal', CONSTANTS)


def test_pbd_triangle_conformal_constants():
    check_missing_constants('pbd_triangle_conformal', CONSTANTS)
