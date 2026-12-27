"""cloth_porous_heat on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import numpy as np
import pytest

from tests.cloth.thermal import test_cloth_porous_heat as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('mode,count', [('forward', 1), ('reverse', 7), ('closed', 7), ('balanced', 1), ('masked', 7), ('mixed', 129)])
@pytest.mark.parametrize('level', ['nki'])
def test_exchange(mode, count, level, tmp_path):
    with on_chip():
        kernel_cases.test_exchange(mode, count, level, tmp_path)


def test_broadcast_single_triangle():
    """The simulator case's closed-form values, within one float32 ulp.

    The simulator reproduces them exactly. On the chip the face heat came back as 35.999996 (36), the fluid
    heats as -179.99998 (-180) and 143.99998 (144), each one float32 ulp away, and the temperature exactly:
    the core's float32 division rounds differently from IEEE. One ulp is that measured difference; the
    reference comparison of test_exchange keeps the simulator's own limits.
    """
    from neuron_sim.cloth.thermal.cloth_porous_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0]]], np.float32)
    with on_chip(), simulator_only():
        result = kernel.cloth_porous_heat(position, np.array([[0, 1, 2]]), np.full((1, 3), 18, np.float32),
                                          2, 12, 4, 30, 6, 0.25, 4, 4, 0.5, 0.5)
    for actual, expected in ((result.face_heat, [[36]]), (result.fluid_heat_minus, [[-180]]),
                             (result.fluid_heat_plus, [[144]]), (result.temperature, [[24, 24, 24]])):
        np.testing.assert_array_max_ulp(actual, np.asarray(expected, np.float32), maxulp=1)
