"""pbd_vector_angle_limits as an after term: edges 0-1 and 0-3 held within an eighth of a radian."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_vector_angle_limits
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(lower=np.zeros((2, 1)), upper=np.full((2, 1), .125), compliance=np.zeros((2, 1)),
                 endpoints=np.array([[0, 1, 0, 3]]), constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_vector_angle_limits_term():
    check_continued('pbd_vector_angle_limits', CONSTANTS)


def test_pbd_vector_angle_limits_constants():
    check_missing_constants('pbd_vector_angle_limits', CONSTANTS)


@pytest.mark.simulator
def test_pbd_vector_angle_limits_simulator():
    check_device(pbd_vector_angle_limits.run, CONSTANTS)
