"""mpm_cloth_body on a NeuronCore: the simulator cases of test_mpm_cloth_body.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_cloth_body as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_joint_on_trainium = device_variant(cases.test_joint, cases, level='nki')
