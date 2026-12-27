"""mpm_sph_heat on a NeuronCore: the simulator cases of test_mpm_sph_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_sph_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

advance = device_fixture(cases.advance, cases)

test_reductions_on_trainium = device_variant(cases.test_reductions, cases)
test_cross_intervals_on_trainium = device_variant(cases.test_cross_intervals, cases)
test_thermostats_on_trainium = device_variant(cases.test_thermostats, cases)
test_empty_neighborhood_on_trainium = device_variant(cases.test_empty_neighborhood, cases)
test_strict_radius_and_insulation_on_trainium = device_variant(cases.test_strict_radius_and_insulation, cases)
test_release_reuse_on_trainium = device_variant(cases.test_release_reuse, cases)
test_mixed_batches_on_trainium = device_variant(cases.test_mixed_batches, cases)
