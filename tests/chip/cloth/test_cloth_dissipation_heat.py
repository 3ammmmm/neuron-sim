"""cloth_dissipation_heat on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_dissipation_heat as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_nki(case):
    with on_chip():
        kernel_cases.test_nki(case)


@pytest.mark.parametrize('level', ['nki'])
def test_lost_contribution(level, monkeypatch, tmp_path):
    with on_chip():
        kernel_cases.test_lost_contribution(level, monkeypatch, tmp_path)
