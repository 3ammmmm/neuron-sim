"""mpm_pbd_heat on a NeuronCore: the simulator cases of test_mpm_pbd_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_pbd_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

execute = device_fixture(cases.execute, cases, scope='module')
mixed = device_fixture(cases.mixed, cases, param=None, scope='module')

test_attachment_on_trainium = device_variant(cases.test_attachment, cases, launched_in_setup=True)
test_next_frame_on_trainium = device_variant(cases.test_next_frame, cases)
test_heat_on_trainium = device_variant(cases.test_heat, cases, level='nki')
