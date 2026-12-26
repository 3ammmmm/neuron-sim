"""pbd_velocity_tangent as an after term: both edges of the mixed scene held at zero length rate."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_velocity_tangent
from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_directional_damping import check_velocity, check_velocity_device

CONSTANTS = dict(endpoints=np.array([[0, 1], [1, 3]]), constraint_valid=np.ones((2, 2), bool),
                 length_rate=np.zeros((2, 2)), side=np.zeros((2, 2), np.int64), iterations=3)


def test_pbd_velocity_tangent_term():
    check_velocity('pbd_velocity_tangent', CONSTANTS)


def test_pbd_velocity_tangent_constants():
    check_missing_constants('pbd_velocity_tangent', CONSTANTS)


@pytest.mark.simulator
def test_pbd_velocity_tangent_simulator():
    check_velocity_device(pbd_velocity_tangent.run, CONSTANTS)
