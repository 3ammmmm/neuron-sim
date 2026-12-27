"""``cable_reel_substeps`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_reel_substeps.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_reel_substeps as simulator
from tests.cable.supports.test_cable_reel_substeps import dtype, solve  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_reverse = only(on_trainium(simulator.test_kernel_reverse), 'solve', 'nki')
test_clip_after_sampling = only(on_trainium(simulator.test_clip_after_sampling), 'solve', 'nki')
test_nonuniform_slack = only(on_trainium(simulator.test_nonuniform_slack), 'solve', 'nki')
test_shared_node_release = only(on_trainium(simulator.test_shared_node_release), 'solve', 'nki')
test_oblique = only(on_trainium(simulator.test_oblique), 'solve', 'nki')
test_kernel_no_sweeps = only(on_trainium(simulator.test_kernel_no_sweeps), 'solve', 'nki')
test_kernel_fixed_pair = only(on_trainium(simulator.test_kernel_fixed_pair), 'solve', 'nki')
test_runtime_paths = only(on_trainium(simulator.test_runtime_paths), 'solve', 'nki')
test_empty_edges = only(on_trainium(simulator.test_empty_edges), 'solve', 'nki')
