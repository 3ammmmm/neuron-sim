"""cloth_wet_anchor on a NeuronCore: the simulator cases of test_cloth_wet_anchor.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.cloth_rigid import test_cloth_wet_anchor as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_step_on_trainium = device_variant(cases.test_step, cases, level='nki')
