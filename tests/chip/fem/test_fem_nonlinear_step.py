"""fem_nonlinear_step on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_nonlinear_step as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_step = on_chip(simulator.test_step, level='nki')
