"""motor_switch_cycle on a NeuronCore: the simulator cases of tests/actuation/drives/test_motor_switch_cycle.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.drives.test_motor_switch_cycle'))
