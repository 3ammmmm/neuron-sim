"""cloth_sliding_seam on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_sliding_seam as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
@pytest.mark.parametrize('stitches', [1, 3])
@pytest.mark.parametrize('tier', ['nki'])
def test_seam(tier, stitches, case, monkeypatch, tmp_path):
    with on_chip():
        kernel_cases.test_seam(tier, stitches, case, monkeypatch, tmp_path)


def test_nki_history_reconnect():
    with on_chip():
        kernel_cases.test_nki_history_reconnect()
