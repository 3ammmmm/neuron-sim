"""cloth_seam_water on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.seams import test_cloth_seam_water as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize(('case', 'count'), [('basic', 1), ('dynamic', 7), ('break', 3), ('reverse', 5), ('shared', 4), ('supply', 1), ('space', 2), ('duplicate', 1), ('relay', 3), ('empty', 1), ('inactive', 2), ('failed', 1), ('zero_dt', 7), ('invalid_wet', 3), ('corners', 5), ('tail', 129)])
def test_step(level, case, count, tmp_path):
    with on_chip():
        kernel_cases.test_step(level, case, count, tmp_path)
