"""cloth_moisture_mass on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_moisture_mass as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
@pytest.mark.parametrize('level', ['nki'])
def test_step(case, level, tmp_path):
    with on_chip():
        kernel_cases.test_step(case, level, tmp_path)
