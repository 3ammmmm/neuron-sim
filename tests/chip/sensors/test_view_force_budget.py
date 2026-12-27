"""view_force_budget on a NeuronCore: the simulator cases, each launch on the device, against the reference."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_view_force_budget as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize("case,nenv", [
    ("single", 1), ("random", 7), ("combinations", 1), ("cancel", 7), ("invalid", 7),
    ("missing", 7), ("absent", 1), ("tail", 129), ("invalid", 129),
])
def test_budget(case, nenv, tmp_path):
    cases.test_budget(case, nenv, False, tmp_path)
