"""fem_prestrain on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_prestrain as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_nki = on_chip(simulator.test_nki)
test_nki_rebind_prestrain = on_chip(simulator.test_nki_rebind_prestrain)
