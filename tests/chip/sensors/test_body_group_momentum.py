"""body_group_momentum on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_body_group_momentum import (  # noqa: F401
    compiler, launch, test_change_membership, test_pure_orbit, test_random_frames_and_overlap,
    test_rigid_translation, test_rotated_single_spin,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['nki'], indirect=True, ids=['chip'])]


def test_nki_array_entry(launch, on_chip):  # noqa: F811
    """The simulator test, with the two launches counted on the device instead of in ``nki.simulate``; ``launch`` only
    carries the module's parametrization."""
    import numpy as np

    from neuron_sim.sensors.observation.body_group_momentum import kernel as group
    from tests.sensors.observation import test_body_group_momentum as cases
    inputs = cases.sample(np.float32, 129, False)
    before = on_chip.launches
    cases.kernel_check(inputs, group.body_group_momentum(*inputs))
    assert on_chip.launches - before == 2
