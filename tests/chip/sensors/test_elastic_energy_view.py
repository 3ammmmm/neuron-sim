"""elastic_energy_view on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_elastic_energy_view as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('scenario', ['cycle', 'tension', 'compression', 'spring', 'damper', 'remap', 'tail', 'single'])
def test_energy(scenario, tmp_path, monkeypatch):
    cases.test_energy('nki', scenario, tmp_path, monkeypatch)
