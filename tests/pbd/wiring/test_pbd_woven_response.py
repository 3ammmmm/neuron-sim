"""pbd_woven_response as an after term: warp and weft stretched twice their length on half-size charts."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_shear import TRIANGLES
from tests.pbd.wiring.test_pbd_surface_fiber import HALF
from tests.pbd.wiring.test_pbd_weave_lock import YARNS

CONSTANTS = dict(material=HALF, direction=YARNS, tension_compliance=np.full((2, 2, 2), 1e-3),
                 compression_compliance=np.full((2, 2, 2), 2e-3), cross_compliance=np.zeros((2, 2)),
                 triangles=TRIANGLES, constraint_valid=np.ones((2, 2), bool), iterations=2)


def test_pbd_woven_response_term():
    check_continued('pbd_woven_response', CONSTANTS)


def test_pbd_woven_response_constants():
    check_missing_constants('pbd_woven_response', CONSTANTS)
