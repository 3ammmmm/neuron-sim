"""pbd_volume_ratio as an after term: the lifted tetrahedron against its mirror ordering at ratio 1:2."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import check_lifted

CONSTANTS = dict(target_ratio=np.tile([[[1., 2.]]], (2, 1, 1)), compliance=np.full((2, 1), 1e-3),
                 endpoints=np.array([[0, 1, 2, 3], [0, 2, 1, 3]]),
                 membership=np.array([[[True, False], [False, True]]]), constraint_valid=np.ones((2, 1), bool),
                 iterations=3)


def test_pbd_volume_ratio_term():
    check_lifted('pbd_volume_ratio', CONSTANTS)


def test_pbd_volume_ratio_constants():
    check_missing_constants('pbd_volume_ratio', CONSTANTS)
