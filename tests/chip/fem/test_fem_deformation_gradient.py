"""fem_deformation_gradient on the NeuronCore: the simulator cases, bit for bit against the reference."""

import pytest

from tests.fem.core import test_fem_deformation_gradient as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_affine = on_chip(simulator.test_affine)
test_rotations = on_chip(simulator.test_rotations)
test_reorder_shared_face = on_chip(simulator.test_reorder_shared_face)
test_nonbinary_inverse = on_chip(simulator.test_nonbinary_inverse)
test_runtime_nodes_and_tail = on_chip(simulator.test_runtime_nodes_and_tail)
test_empty = on_chip(simulator.test_empty, launch=False)
