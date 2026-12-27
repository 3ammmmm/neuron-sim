"""fem_cavity_pressure on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_cavity_pressure as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_cavity = on_chip(simulator.test_cavity, level='nki')
