"""rolling_camera_projection on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_rolling_camera_projection as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', cases.CASES)
def test_projection(case, tmp_path):
    cases.test_projection(case, 'nki', tmp_path)


# Without cameras every output is empty and nothing is launched; that case stays with the simulator test.
@pytest.mark.parametrize('cameras,objects,points', [(2, 0, 2), (2, 2, 0), (2, 0, 0)])
def test_empty_selection(cameras, objects, points):
    cases.test_empty_selection(cameras, objects, points)
