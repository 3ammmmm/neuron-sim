"""pbd_pulley_chain as an after term: one rope 0-1-3-2 over two pulleys, longer than its rest length.

The term receives the state after the plain step, where the rope 0-1-3-2 is about 5.23 long (7.83 in the start
scene): a rest length of 4 keeps the unilateral rope taut there, so the term moves the nodes."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(ratio=np.ones((2, 1, 3)), rest_length=np.full((2, 1), 4.), compliance=np.full((2, 1), 1e-3),
                 paths=np.array([[0, 1, 3, 2]]), constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_pulley_chain_term():
    check_continued('pbd_pulley_chain', CONSTANTS)


def test_pbd_pulley_chain_constants():
    check_missing_constants('pbd_pulley_chain', CONSTANTS)
