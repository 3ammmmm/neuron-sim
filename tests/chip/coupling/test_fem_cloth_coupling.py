"""fem_cloth_coupling on a NeuronCore: the simulator cases of test_fem_cloth_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_fem_cloth_coupling as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

level = device_fixture(cases.level, cases, param='level1')

test_nonmatching_weights_and_shared_tets_on_trainium = device_variant(cases.test_nonmatching_weights_and_shared_tets,
                                                                      cases)
test_repeated_corners_and_disabled_padding_on_trainium = device_variant(
    cases.test_repeated_corners_and_disabled_padding, cases)
test_coincident_anchors_on_trainium = device_variant(cases.test_coincident_anchors, cases)
test_current_face_two_frames_on_trainium = device_variant(cases.test_current_face_two_frames, cases)
test_rotated_world_frame_on_trainium = device_variant(cases.test_rotated_world_frame, cases)
test_empty_ties_still_advance_on_trainium = device_variant(cases.test_empty_ties_still_advance, cases)
