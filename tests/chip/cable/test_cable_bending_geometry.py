"""``cable_bending_geometry`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_bending_geometry.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_bending_geometry as simulator
from tests.cable.core.test_cable_bending_geometry import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_triple = on_trainium(simulator.test_kernel_triple)
test_collinear_threshold = on_trainium(simulator.test_collinear_threshold)
test_kernel_reversed_numbering = on_trainium(simulator.test_kernel_reversed_numbering)
test_kernel_separate_cables = on_trainium(simulator.test_kernel_separate_cables)
test_kernel_common_rotations = on_trainium(simulator.test_kernel_common_rotations)
test_kernel_single_environment_frame = on_trainium(simulator.test_kernel_single_environment_frame)
test_zero_middle_edge = on_trainium(simulator.test_zero_middle_edge)
test_no_joint = on_trainium(simulator.test_no_joint)
test_extreme_edge_lengths = on_trainium(simulator.test_extreme_edge_lengths)
