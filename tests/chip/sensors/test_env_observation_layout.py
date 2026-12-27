"""env_observation_layout on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launches`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_env_observation_layout import (  # noqa: F401
    launches, test_adjacent_fields, test_history_frames, test_missing, test_roundtrip, test_runtime_descriptors,
    test_strided_subset,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launches', ['nki'], indirect=True, ids=['chip'])]
