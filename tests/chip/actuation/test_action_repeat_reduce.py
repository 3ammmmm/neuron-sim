"""action_repeat_reduce on a NeuronCore: the simulator cases of tests/actuation/core/test_action_repeat_reduce.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.core.test_action_repeat_reduce'))
