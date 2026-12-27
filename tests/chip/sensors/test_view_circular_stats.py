"""view_circular_stats on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_circular_stats import test_nki  # noqa: F401

pytestmark = pytest.mark.chip
