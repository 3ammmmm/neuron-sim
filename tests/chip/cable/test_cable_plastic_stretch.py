"""``cable_plastic_stretch`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_plastic_stretch.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_plastic_stretch as simulator
from tests.cable.core.test_cable_plastic_stretch import dtype, launch  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_load_unload_retighten = only(on_trainium(simulator.test_load_unload_retighten), 'launch', 'level1')
test_fixed_support_and_junction = only(on_trainium(simulator.test_fixed_support_and_junction), 'launch', 'level1')
test_two_fixed_ends = only(on_trainium(simulator.test_two_fixed_ends), 'launch', 'level1')
test_kernel_no_response = only(on_trainium(simulator.test_kernel_no_response), 'launch', 'level1')
test_free_flow_and_perfect_plasticity = only(on_trainium(simulator.test_free_flow_and_perfect_plasticity),
                                             'launch', 'level1')
test_yield_equality_and_tail = only(on_trainium(simulator.test_yield_equality_and_tail), 'launch', 'level1')
test_heterogeneous_series = only(on_trainium(simulator.test_heterogeneous_series), 'launch', 'level1')
