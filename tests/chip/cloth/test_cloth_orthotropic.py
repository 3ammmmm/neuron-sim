"""cloth_orthotropic on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_orthotropic as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_level1(case):
    with on_chip():
        kernel_cases.test_level1(case)
