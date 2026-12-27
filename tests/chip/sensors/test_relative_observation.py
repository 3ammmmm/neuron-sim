"""relative_observation on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, ``Kernel.simulate_batch``, which ``on_chip``
sends to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_relative_observation import (  # noqa: F401
    execute, nenv, run, test_bad_selected_only, test_device_rejects_out_of_range, test_kernel_transport,
    test_mask_and_reset, test_rebind, test_reorder, test_world_and_self,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('execute', ['nki'], indirect=True, ids=['chip'])]


def test_nki_launcher(execute):  # noqa: F811
    """The simulator test; ``execute`` only carries the module's parametrization."""
    from tests.sensors.observation import test_relative_observation as cases
    cases.test_nki_launcher()


@pytest.mark.parametrize('envs,bodies', [(1, 1), (7, 3), (129, 9)])
def test_nki_public_entry(execute, envs, bodies):  # noqa: F811
    """The public entry, the cases that launch (no environments launches nothing and stays with the simulator test);
    ``execute`` only carries the module's parametrization."""
    from tests.sensors.observation import test_relative_observation as cases
    cases.test_nki_public_entry(envs, bodies)
