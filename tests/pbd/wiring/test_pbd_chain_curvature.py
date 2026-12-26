"""pbd_chain_curvature as an after term: a bent open chain 0-1-3-2 straightened toward zero curvature."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(target_curvature=np.zeros((2, 4, 3)), reference_length=np.full((2, 3), 2.),
                 compliance=np.full((2, 4), 1e-3), chain=np.array([0, 1, 3, 2]), closed=False,
                 constraint_valid=np.ones((2, 4), bool), iterations=2)


def test_pbd_chain_curvature_term():
    check_continued('pbd_chain_curvature', CONSTANTS)


def test_pbd_chain_curvature_constants():
    check_missing_constants('pbd_chain_curvature', CONSTANTS)
