"""view_channel_lag on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_view_channel_lag as cases
from tests.sensors.observation.test_view_channel_lag import program, test_nki  # noqa: F401

pytestmark = pytest.mark.chip


def test_reuse(program, request):  # noqa: F811
    cases.test_reuse('nki', program, request)


@pytest.mark.parametrize('width', [1, 2])
def test_nki_short(width):
    cases.test_nki_short(width)


def test_async_history(tmp_path):
    cases.test_async_history('nki', tmp_path)
