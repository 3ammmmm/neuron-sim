"""observation_pack on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device. ``test_bad_routes`` (refused before any launch) and the cases of ``test_kernel_empty_selection``
without environments or without width (nothing to launch) give the device no work and are left to the simulator.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_pack import (  # noqa: F401
    launch, test_exact_round_trip, test_illegal_last_row, test_padding_isolation, test_reuse,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['nki'], indirect=True, ids=['chip'])]


def test_kernel_empty_selection(launch):  # noqa: F811
    """An empty route list over 7 environments and width 4: packed and unpacked on the device (two launches)."""
    from tests.sensors.observation import test_observation_pack as cases
    cases.test_kernel_empty_selection(launch, 7, 4)
