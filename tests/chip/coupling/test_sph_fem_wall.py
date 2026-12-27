"""sph_fem_wall on a NeuronCore: the simulator cases of test_sph_fem_wall.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_fem_wall as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases)

test_wall_on_trainium = device_variant(cases.test_wall, cases)
test_shared_on_trainium = device_variant(cases.test_shared, cases)
test_continuous_batches_on_trainium = device_variant(cases.test_continuous_batches, cases)
test_nki_mutations_on_trainium = device_variant(cases.test_nki_mutations, cases)
