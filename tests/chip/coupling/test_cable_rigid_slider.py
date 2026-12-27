"""cable_rigid_slider on a NeuronCore: the simulator cases of test_cable_rigid_slider.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.cable_rigid import test_cable_rigid_slider as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_slider_on_trainium = device_variant(cases.test_slider, cases, level='nki')
