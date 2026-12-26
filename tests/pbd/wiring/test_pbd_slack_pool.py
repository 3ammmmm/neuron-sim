"""pbd_slack_pool as an after term: two stretched polylines sharing a budget smaller than their stretch."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(rest_length=np.tile([[4., 1.]], (2, 1)), lower=np.zeros((2, 2)), upper=np.full((2, 2), .5),
                 weight=np.tile([[1., 2.]], (2, 1)), budget=np.full(2, .5), compliance=np.zeros(2),
                 paths=(np.array([0, 1, 3]), np.array([1, 2])), branch_valid=np.ones((2, 2), bool), iterations=3)


def test_pbd_slack_pool_term():
    check_continued('pbd_slack_pool', CONSTANTS)


def test_pbd_slack_pool_constants():
    check_missing_constants('pbd_slack_pool', CONSTANTS)
