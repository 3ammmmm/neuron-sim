"""observation_packet_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_packet_view import (  # noqa: F401
    run, test_arrival_and_slot_ties, test_branch_reset_carry, test_exact_ticks, test_four_frames,
    test_missing_and_nonfinite, test_permuted_streams,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]


def test_nki_empty_table(run):  # noqa: F811
    """The simulator test; ``run`` only carries the module's parametrization."""
    from tests.sensors.observation import test_observation_packet_view as cases
    cases.test_nki_empty_table()
