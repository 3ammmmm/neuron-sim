"""observation_noise on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_noise import (  # noqa: F401
    test_clip_only_final_reading, test_kernel_three_frames,
)

pytestmark = pytest.mark.chip
