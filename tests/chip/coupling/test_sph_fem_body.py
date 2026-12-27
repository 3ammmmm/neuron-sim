"""sph_fem_body on a NeuronCore: the simulator cases of test_sph_fem_body.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_fem_body as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

evaluate = device_fixture(cases.evaluate, cases)

test_kernel_shared_nodes_on_trainium = device_variant(cases.test_kernel_shared_nodes, cases)
test_eccentric_two_bodies_on_trainium = device_variant(cases.test_eccentric_two_bodies, cases)
test_fixed_and_zero_mass_on_trainium = device_variant(cases.test_fixed_and_zero_mass, cases)
test_empty_neighborhood_on_trainium = device_variant(cases.test_empty_neighborhood, cases)
test_internal_collapsed_unbound_on_trainium = device_variant(cases.test_internal_collapsed_unbound, cases)
test_kernel_two_steps_on_trainium = device_variant(cases.test_kernel_two_steps, cases)
test_delayed_support_on_trainium = device_variant(cases.test_delayed_support, cases)
test_rebind_removes_old_loads_on_trainium = device_variant(cases.test_rebind_removes_old_loads, cases)
test_particle_pair_and_bad_mass_on_trainium = device_variant(cases.test_particle_pair_and_bad_mass, cases)
test_tail_129_on_trainium = device_variant(cases.test_tail_129, cases)
