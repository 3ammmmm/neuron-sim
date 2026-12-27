"""cloth_seam_vent on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.seams import test_cloth_seam_vent as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['empty', 'sealed', 'coincident', 'internal', 'competition', 'intake', 'reverse', 'paused', 'inactive', 'invalid', 'tail', 'distinct', 'dry', 'reordered', 'replay', 'clear'])
def test_vent(level, case, tmp_path, monkeypatch):
    with on_chip():
        kernel_cases.test_vent(level, case, tmp_path, monkeypatch)
