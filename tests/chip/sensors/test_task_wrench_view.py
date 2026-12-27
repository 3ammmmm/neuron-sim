"""task_wrench_view on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_task_wrench_view as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', ['couple', 'offset', 'reverse', 'shared', 'switch', 'tail', 'invalid', 'empty'])
def test_task_loads(name, tmp_path):
    cases.test_task_loads('nki', name, tmp_path)
