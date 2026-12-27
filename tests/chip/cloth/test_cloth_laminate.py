"""cloth_laminate on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_laminate as kernel_cases
from tests.cloth.core.test_cloth_laminate import run  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('kind,nenv', [('single', 1), ('symmetric', 7), ('asymmetric', 7), ('reverse', 7), ('rotated', 7), ('disabled', 7), ('invalid', 7), ('collapse', 7), ('wrapped', 1), ('tail', 129)])
def test_response(run, kind, nenv):
    with on_chip():
        kernel_cases.test_response(run, kind, nenv)
