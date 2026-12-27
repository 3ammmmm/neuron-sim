"""gravity_energy_view on a NeuronCore: the simulator tests, each kernel launch on the device.

``program`` gives the built leaf as the simulator tests' fixture does; its ``simulate_batch``, which ``on_chip``
sends to the device, never calls the NKI simulator, which the tests check for every level but ``nki``.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_gravity_energy_view import test_frames, test_physical_tail  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.gravity_energy_view import kernel as device
    leaf = device.build(nbody=5, ngroup=4)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    return 'chip', leaf
