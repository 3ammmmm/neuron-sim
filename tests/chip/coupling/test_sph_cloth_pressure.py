"""sph_cloth_pressure on a NeuronCore: the simulator cases of test_sph_cloth_pressure.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_cloth_pressure as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

shared = cases.shared
execute = device_fixture(cases.execute, cases)

test_pressure_on_trainium = device_variant(cases.test_pressure, cases)
test_two_frames_on_trainium = device_variant(cases.test_two_frames, cases)
