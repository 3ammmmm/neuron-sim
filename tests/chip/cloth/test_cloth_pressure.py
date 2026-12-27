"""cloth_pressure on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.loads import test_cloth_pressure as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('name,args', [pytest.param(name, args, id=name) for name, args in kernel_cases._cases()])
def test_pressure(tmp_path, level, name, args):
    with on_chip():
        kernel_cases.test_pressure(tmp_path, level, name, args)
