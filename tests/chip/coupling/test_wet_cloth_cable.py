"""wet_cloth_cable on a NeuronCore: the simulator cases of test_wet_cloth_cable.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_wet_cloth_cable as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_wet_seam_on_trainium = device_variant(cases.test_wet_seam, cases, level='nki')
