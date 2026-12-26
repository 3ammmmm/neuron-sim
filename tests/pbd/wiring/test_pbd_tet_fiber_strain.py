"""pbd_tet_fiber_strain as an after term: one fiber along the rest z axis.

The flat scene stretches that fiber far past its limit.
"""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_tet_fiber_strain
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import REST, TET, check_device

CONSTANTS = dict(reference=REST, tets=TET, directions=np.array([[[0., 0, 1]]]), compression=np.full((2, 1, 1), .1),
                 extension=np.full((2, 1, 1), .1), compliance=np.zeros((2, 1, 1)),
                 constraint_valid=np.ones((2, 1, 1), bool), iterations=2)


def test_pbd_tet_fiber_strain_term():
    check_continued('pbd_tet_fiber_strain', CONSTANTS)


def test_pbd_tet_fiber_strain_constants():
    check_missing_constants('pbd_tet_fiber_strain', CONSTANTS)


@pytest.mark.simulator
def test_pbd_tet_fiber_strain_simulator():
    check_device(pbd_tet_fiber_strain.run, CONSTANTS)
