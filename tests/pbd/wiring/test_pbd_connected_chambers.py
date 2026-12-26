"""pbd_connected_chambers as an after term: the lifted tetrahedron as one chamber whose gas targets volume 0.6."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import FACES, check_lifted

CONSTANTS = dict(reference_volume=np.full((2, 1), .5), coefficient=np.full((2, 1), 1.2),
                 external_pressure=np.ones((2, 1)), compliance=np.full((2, 1), 1e-3), triangles=FACES,
                 face_region=np.zeros(4, int), region_group=np.zeros(1, int), constraint_valid=np.ones((2, 1), bool),
                 iterations=3)


def test_pbd_connected_chambers_term():
    check_lifted('pbd_connected_chambers', CONSTANTS)


def test_pbd_connected_chambers_constants():
    check_missing_constants('pbd_connected_chambers', CONSTANTS)
