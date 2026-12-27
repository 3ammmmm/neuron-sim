"""cloth_membrane_damping on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_membrane_damping as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
@pytest.mark.parametrize('level', ['level1'])
def test_damping(case, level, tmp_path):
    with on_chip():
        kernel_cases.test_damping(case, level, tmp_path)
