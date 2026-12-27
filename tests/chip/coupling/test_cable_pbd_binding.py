"""cable_pbd_binding on a NeuronCore: both frames of every topology against the NumPy reference.

The frames, inputs and comparison are those of the simulator test; only the launches go to the device.
"""

import pytest

from neuron_sim.runtime import executor
from tests.coupling.deformable.test_cable_pbd_binding import CASES, _compare, exercise

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module', params=CASES, ids=[case[0] for case in CASES])
def chip_frames(request):
    with executor.using('trn') as scope:
        frames = exercise(request.param, lambda program: program.simulate_batch)
    assert scope.launches > 0
    return frames


@pytest.mark.parametrize('step', [0, 1])
def test_projection_on_trainium(chip_frames, step):
    actual, expected, data = chip_frames[step]
    _compare(data, actual, expected)
