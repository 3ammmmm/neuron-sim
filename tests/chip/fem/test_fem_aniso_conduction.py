"""fem_aniso_conduction on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_aniso_conduction as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_conduction = on_chip(simulator.test_conduction, level='nki')
test_nki_closed_form = on_chip(simulator.test_nki_closed_form)
