"""pbd_principal_limits as an after term: normal strains held within a tenth."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_principal_limits
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import REST, TET, check_device

CONSTANTS = dict(reference=REST, lower=np.full((2, 1, 3), -.1), upper=np.full((2, 1, 3), .1),
                 compliance=np.zeros((2, 1, 3)), tets=TET, constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_principal_limits_term():
    check_continued('pbd_principal_limits', CONSTANTS)


def test_pbd_principal_limits_constants():
    check_missing_constants('pbd_principal_limits', CONSTANTS)


@pytest.mark.simulator
def test_pbd_principal_limits_simulator():
    check_device(pbd_principal_limits.run, CONSTANTS)
