"""drive_power_efficiency on a NeuronCore: the simulator cases of tests/actuation/drives/test_drive_power_efficiency.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.drives.test_drive_power_efficiency'))
