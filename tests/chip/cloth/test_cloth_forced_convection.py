"""cloth_forced_convection on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_forced_convection as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', kernel_cases.CASES)
def test_nki(name):
    with on_chip():
        kernel_cases.test_nki(name)
