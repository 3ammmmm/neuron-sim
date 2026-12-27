"""cloth_hygrostrain on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_hygrostrain as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize(('case', 'count'), [('free', 1), ('anisotropic', 7), ('cycle', 7), ('shared', 7), ('degenerate', 7), ('wet_limit', 7), ('invalid', 7), ('tail', 129)])
def test_hygrostrain(level, case, count, tmp_path):
    with on_chip():
        kernel_cases.test_hygrostrain(level, case, count, tmp_path)
