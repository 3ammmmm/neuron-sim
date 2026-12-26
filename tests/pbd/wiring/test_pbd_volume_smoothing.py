"""pbd_volume_smoothing as an after term: the closed surface of the lifted tetrahedron smoothed at volume 0.6."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import FACES, check_lifted

CONSTANTS = dict(rest_volume=np.full((2, 1), .6), compliance=np.full((2, 1), 1e-2), triangles=FACES,
                 face_component=np.zeros(4, int), face_valid=np.ones((2, 4), bool), iterations=2)


def test_pbd_volume_smoothing_term():
    check_lifted('pbd_volume_smoothing', CONSTANTS)


def test_pbd_volume_smoothing_constants():
    check_missing_constants('pbd_volume_smoothing', CONSTANTS)
