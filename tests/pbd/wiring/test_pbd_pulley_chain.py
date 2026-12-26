"""pbd_pulley_chain as an after term: one rope 0-1-3-2 over two pulleys, longer than its rest length."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(ratio=np.ones((2, 1, 3)), rest_length=np.full((2, 1), 6.), compliance=np.full((2, 1), 1e-3),
                 paths=np.array([[0, 1, 3, 2]]), constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_pulley_chain_term():
    check_continued('pbd_pulley_chain', CONSTANTS)


def test_pbd_pulley_chain_constants():
    check_missing_constants('pbd_pulley_chain', CONSTANTS)
