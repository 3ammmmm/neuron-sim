"""observation_derivative on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_derivative import test_simulated, test_wrong_extrapolation  # noqa: F401

pytestmark = pytest.mark.chip
