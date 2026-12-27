"""cloth_seam_vent on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_seam_vent as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['empty', 'sealed', 'coincident', 'internal', 'competition', 'intake', 'reverse', 'paused', 'inactive', 'invalid', 'tail', 'distinct', 'dry', 'reordered', 'replay', 'clear'])
def test_vent(level, case, tmp_path, monkeypatch):
    with on_chip():
        kernel_cases.test_vent(level, case, tmp_path, monkeypatch)
