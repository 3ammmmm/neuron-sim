"""fem_interface_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_interface_heat as simulator
from tests.support.chip_mirror import device_only, on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('case', 'nenv'), simulator.CASES)
def test_nki(case, nenv):
    """``simulator.test_nki`` with the launches counted on the device instead of in ``nki.simulate``."""
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device

    args = simulator._case(case, nenv)
    side_a, side_b, resistance, dt, active = args
    kernel = device.build(side_a, side_b)
    with device_only() as launches:
        actual = kernel.run(side_a, side_b, resistance, dt, active=active)
    assert launches == [kernel.segment] * ((nenv + 127) // 128)
    simulator._kernel_check(case, args, actual)

test_nki_reuse_across_frames = on_chip(simulator.test_nki_reuse_across_frames)
test_nki_empty = on_chip(simulator.test_nki_empty, launch=False)
test_nki_zero_capacity = on_chip(simulator.test_nki_zero_capacity)
