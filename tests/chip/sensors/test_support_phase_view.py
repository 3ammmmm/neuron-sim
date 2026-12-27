"""support_phase_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``backend`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_support_phase_view import (  # noqa: F401
    backend, test_stream,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('backend', ['nki'], indirect=True, ids=['chip'])]
