"""pbd_open_chamber as an after term: three faces of the lifted tetrahedron, capped over the ring 0-1-2."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import FACES, check_lifted

CONSTANTS = dict(rest_volume=np.full(2, .6), compliance=np.full(2, 1e-3), triangles=FACES[:3],
                 rings=(np.array([0, 1, 2]),), constraint_valid=np.ones(2, bool), iterations=3)


def test_pbd_open_chamber_term():
    check_lifted('pbd_open_chamber', CONSTANTS)


def test_pbd_open_chamber_constants():
    check_missing_constants('pbd_open_chamber', CONSTANTS)
