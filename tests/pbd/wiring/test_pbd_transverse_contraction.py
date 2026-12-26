"""pbd_transverse_contraction as an after term: the transverse axes follow a quarter of the axial stretch."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_transverse_contraction
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import REST, TET, check_device

CONSTANTS = dict(reference=REST, contraction=np.full((2, 1, 2), .25), compliance=np.zeros((2, 1, 2)), tets=TET,
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_transverse_contraction_term():
    check_continued('pbd_transverse_contraction', CONSTANTS)


def test_pbd_transverse_contraction_constants():
    check_missing_constants('pbd_transverse_contraction', CONSTANTS)


@pytest.mark.simulator
def test_pbd_transverse_contraction_simulator():
    check_device(pbd_transverse_contraction.run, CONSTANTS)
