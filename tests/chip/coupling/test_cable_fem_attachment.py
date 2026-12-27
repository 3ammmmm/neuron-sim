"""cable_fem_attachment on a NeuronCore: the simulator cases of test_cable_fem_attachment.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_cable_fem_attachment as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases, scope='module')
mixed = device_fixture(cases.mixed, cases, param=None, scope='module')

test_frame_on_trainium = device_variant(cases.test_frame, cases, launched_in_setup=True)
test_closed_form_on_trainium = device_variant(cases.test_closed_form, cases)
test_kernel_empty_on_trainium = device_variant(cases.test_kernel_empty, cases)
test_short_batch_on_trainium = device_variant(cases.test_short_batch, cases)
