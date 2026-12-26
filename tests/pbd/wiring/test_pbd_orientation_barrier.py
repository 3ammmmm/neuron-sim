"""pbd_orientation_barrier as an after term: the flat scene has no volume, below half the rest volume."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_orientation_barrier
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import REST, TET, check_device

CONSTANTS = dict(reference=REST, endpoints=TET, min_ratio=np.full((2, 1), .5), compliance=np.zeros((2, 1)),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_orientation_barrier_term():
    check_continued('pbd_orientation_barrier', CONSTANTS)


def test_pbd_orientation_barrier_constants():
    check_missing_constants('pbd_orientation_barrier', CONSTANTS)


@pytest.mark.simulator
def test_pbd_orientation_barrier_simulator():
    check_device(pbd_orientation_barrier.run, CONSTANTS)
