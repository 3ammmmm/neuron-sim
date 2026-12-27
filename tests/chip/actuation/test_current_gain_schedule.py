"""current_gain_schedule on a NeuronCore: the simulator cases of tests/actuation/drives/test_current_gain_schedule.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.drives.test_current_gain_schedule'))
