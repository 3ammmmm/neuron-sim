"""observation_history on a NeuronCore: the simulator sequences, device state fed back across frames."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_observation_history as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,width', [(1, 1), (7, 3), (129, 8)])
@pytest.mark.parametrize('capacity', [1, 5])
def test_sequence(nenv, width, capacity):
    from neuron_sim.sensors.observation.observation_history import kernel as history
    cases.check_sequence(history.observation_history, nenv, capacity, width, 3 * capacity + 2)


@pytest.mark.parametrize('nenv', [7, 129])
def test_empty_read(nenv):
    from neuron_sim.sensors.observation.observation_history import kernel as history
    cases.check_sequence(history.observation_history, nenv, 3, 4, 5, empty=True)
