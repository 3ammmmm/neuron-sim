"""cloth_laminate on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_laminate as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
run = kernel_cases.run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('kind,nenv', [('single', 1), ('symmetric', 7), ('asymmetric', 7), ('reverse', 7), ('rotated', 7), ('disabled', 7), ('invalid', 7), ('collapse', 7), ('wrapped', 1), ('tail', 129)])
def test_response(run, kind, nenv):
    with on_chip():
        kernel_cases.test_response(run, kind, nenv)
