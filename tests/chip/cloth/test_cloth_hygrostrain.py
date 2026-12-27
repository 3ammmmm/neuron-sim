"""cloth_hygrostrain on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_hygrostrain as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize(('case', 'count'), [('free', 1), ('anisotropic', 7), ('cycle', 7), ('shared', 7), ('degenerate', 7), ('wet_limit', 7), ('invalid', 7), ('tail', 129)])
def test_hygrostrain(level, case, count, tmp_path):
    with on_chip():
        kernel_cases.test_hygrostrain(level, case, count, tmp_path)
