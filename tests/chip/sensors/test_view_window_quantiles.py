"""view_window_quantiles on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_window_quantiles import test_nki, test_nki_reuse  # noqa: F401

pytestmark = pytest.mark.chip
