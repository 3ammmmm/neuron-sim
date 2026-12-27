"""cloth_heat_diffusion on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_heat_diffusion as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize(('case', 'nenv'), [('isothermal', 7), ('swap', 1), ('zero_capacity', 7), ('degenerate', 1), ('shared', 1), ('mixed', 129), ('reuse', 7), ('single', 1), ('reversed', 7), ('insulated', 7), ('seam', 1), ('trajectory', 129)])
def test_diffusion(level, case, nenv, tmp_path):
    with on_chip():
        kernel_cases.test_diffusion(level, case, nenv, tmp_path)
