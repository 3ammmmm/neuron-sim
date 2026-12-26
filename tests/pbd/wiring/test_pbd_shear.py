"""pbd_shear as an after term: face 0-1-2 with a sheared material chart, face 2-1-3 with its plane chart."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

TRIANGLES = np.array([[0, 1, 2], [2, 1, 3]])
SHEARED = np.tile([[[0., 0.], [2., 0.], [1., 1.]], [[0., 1.], [2., 0.], [2., 3.]]], (2, 1, 1, 1))
CONSTANTS = dict(material=SHEARED, compliance=np.full((2, 2), 1e-3), triangles=TRIANGLES,
                 constraint_valid=np.ones((2, 2), bool), iterations=2)


def test_pbd_shear_term():
    check_continued('pbd_shear', CONSTANTS)


def test_pbd_shear_constants():
    check_missing_constants('pbd_shear', CONSTANTS)
