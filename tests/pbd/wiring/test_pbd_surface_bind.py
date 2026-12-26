"""pbd_surface_bind as an after term: node 3 bound to a barycentric point of the triangle 0-1-2."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_surface_bind
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(weights=np.tile([.25, .25, .5], (2, 1, 1)), compliance=np.full((2, 1), 1e-3),
                 bindings=np.array([[3, 0, 1, 2]]), constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_surface_bind_term():
    check_continued('pbd_surface_bind', CONSTANTS)


def test_pbd_surface_bind_constants():
    check_missing_constants('pbd_surface_bind', CONSTANTS)


@pytest.mark.simulator
def test_pbd_surface_bind_simulator():
    check_device(pbd_surface_bind.run, CONSTANTS)
