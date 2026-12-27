"""cloth_pressure on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.loads import test_cloth_pressure as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('name,args', [pytest.param(name, args, id=name) for name, args in kernel_cases._cases()])
def test_pressure(tmp_path, level, name, args):
    with on_chip():
        kernel_cases.test_pressure(tmp_path, level, name, args)
