"""observation_time_align on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_time_align import (  # noqa: F401
    test_reuse_with_changed_query_and_cursor, test_sampling,
)

pytestmark = pytest.mark.chip
