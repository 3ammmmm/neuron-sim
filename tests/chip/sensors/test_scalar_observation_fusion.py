"""scalar_observation_fusion on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_scalar_observation_fusion import (  # noqa: F401
    launch, test_dynamic_tail, test_exact_prior, test_heterogeneous, test_missing_and_recovery,
    test_reset_and_freeze, test_wrong_weight,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['nki'], indirect=True, ids=['chip'])]
