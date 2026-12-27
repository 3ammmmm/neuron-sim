"""mpm_cloth_heat on a NeuronCore: the simulator cases of test_mpm_cloth_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_cloth_heat as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

program = cases.program

test_exchange_on_trainium = device_variant(cases.test_exchange, cases, level='nki')
test_single_face_interior_reference_on_trainium = device_variant(cases.test_single_face_interior_reference, cases,
                                                                 level='nki')
test_heat_on_trainium = device_variant(cases.test_heat, cases, level='nki')
