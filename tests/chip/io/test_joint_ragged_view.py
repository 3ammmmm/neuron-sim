"""joint_ragged_view on a NeuronCore: the simulator cases of tests/io/state/test_joint_ragged_view.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay_constraint import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.io.state.test_joint_ragged_view'))
