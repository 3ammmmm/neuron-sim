"""fem_cable_heat on a NeuronCore: the simulator cases of test_fem_cable_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_fem_cable_heat as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

case = cases.case

test_surface_on_trainium = device_variant(cases.test_surface, cases, level='nki')
test_nki_on_trainium = device_variant(cases.test_nki, cases)
