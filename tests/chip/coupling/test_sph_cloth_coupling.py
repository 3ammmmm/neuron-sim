"""sph_cloth_coupling on a NeuronCore: the simulator cases of test_sph_cloth_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_cloth_coupling as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

run = device_fixture(cases.run, cases, param='level1')

test_kernel_shared_nodes_and_signed_pressure_on_trainium = device_variant(
    cases.test_kernel_shared_nodes_and_signed_pressure, cases)
test_frame_readback_on_trainium = device_variant(cases.test_frame_readback, cases)
test_viscous_reversal_on_trainium = device_variant(cases.test_viscous_reversal, cases)
test_fixed_and_degenerate_on_trainium = device_variant(cases.test_fixed_and_degenerate, cases)
test_tail_and_disabled_particles_on_trainium = device_variant(cases.test_tail_and_disabled_particles, cases)
test_coincidence_and_cutoff_on_trainium = device_variant(cases.test_coincidence_and_cutoff, cases)
test_no_samples_on_trainium = device_variant(cases.test_no_samples, cases)
