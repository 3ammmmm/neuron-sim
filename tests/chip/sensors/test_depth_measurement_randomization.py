"""depth_measurement_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

``runner`` launches each leaf with ``Kernel.simulate_batch``, which ``on_chip`` sends to the device; the tests
then check, as for their compiled runner, that the NKI simulator was never called.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_depth_measurement_randomization import (  # noqa: F401
    test_dynamic_calibration, test_kernel_invalid_precedes_dropout, test_midpoint, test_noise_before_clip,
    test_one_pixel_per_environment, test_pixel_tiles, test_strict_dropout, test_tail_samples, test_zero_noise_bounds,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def runner():
    def execute(leaf, *args):
        return leaf.simulate_batch(*args)

    return execute
