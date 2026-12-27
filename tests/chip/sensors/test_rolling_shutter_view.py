"""rolling_shutter_view on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_rolling_shutter_view as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', ['single', 'global', 'mixed', 'rotation', 'invalid', 'tail', 'reuse'])
def test_shutter(case, tmp_path):
    cases.test_shutter(case, 'nki', tmp_path)


# Without cameras every output is empty and nothing is launched; that case stays with the simulator test.
@pytest.mark.parametrize('cameras,bodies,points', [(2, 0, 2), (2, 2, 0), (2, 0, 0)])
def test_empty_selection(cameras, bodies, points):
    cases.test_empty_selection(cameras, bodies, points)
