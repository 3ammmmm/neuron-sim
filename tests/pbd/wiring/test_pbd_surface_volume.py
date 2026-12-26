"""pbd_surface_volume as an after term: the closed surface of the lifted tetrahedron toward volume 0.6."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import FACES, check_lifted

CONSTANTS = dict(rest_volume=np.full((2, 1), .6), compliance=np.full((2, 1), 1e-3), triangles=FACES,
                 face_component=np.zeros(4, int), constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_surface_volume_term():
    check_lifted('pbd_surface_volume', CONSTANTS)


def test_pbd_surface_volume_constants():
    check_missing_constants('pbd_surface_volume', CONSTANTS)
