"""actuator_winding_heat on a NeuronCore: the simulator cases of tests/actuation/core/test_actuator_winding_heat.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.core.test_actuator_winding_heat'))
