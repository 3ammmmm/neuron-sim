"""cloth_thermal_relaxation on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_thermal_relaxation as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case,count', [('thermal', 1), ('axes', 7), ('unload', 7), ('freeze', 7), ('degenerate', 7), ('tail', 129)])
def test_replay(level, case, count, tmp_path):
    with on_chip():
        kernel_cases.test_replay(level, case, count, tmp_path)


def test_equilibrium_only():
    with on_chip():
        kernel_cases.test_equilibrium_only()
