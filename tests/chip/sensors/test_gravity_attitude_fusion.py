"""gravity_attitude_fusion on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_gravity_attitude_fusion as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,count,frames', [('yaw', 1, 1), ('freefall', 7, 1), ('acceleration', 7, 1),
                                               ('missing', 7, 1), ('limit', 1, 1), ('history', 7, 3),
                                               ('reset', 129, 3)])
def test_fusion(case, count, frames, tmp_path, monkeypatch):
    cases.test_fusion('nki', case, count, frames, tmp_path, monkeypatch)
