"""cloth_permeability on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.loads import test_cloth_permeability as kernel_cases
from tests.cloth.loads.test_cloth_permeability import frames  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module', autouse=True)
def trainium():
    """The module-scoped ``frames`` fixture launches its two frames during setup: launch them on the core.

    Autouse module fixtures are set up before the other module fixtures. Inside the block the fixture's
    ``simulator_only`` witness is the device one, so every frame must have launched on the core.
    """
    with on_chip():
        yield


@pytest.mark.parametrize('frames', ['nki'], indirect=True)
@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_frames(frames, case):
    kernel_cases.test_frames(frames, case)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('width', [1, 2])
def test_nki_broadcast(count, width):
    with on_chip():
        kernel_cases.test_nki_broadcast(count, width)


@pytest.mark.parametrize('name,value', [('porosity', -0.1), ('porosity', 1.1), ('impedance', 0.0), ('impedance', -1.0)])
def test_nki_invalid_material(name, value):
    with on_chip():
        kernel_cases.test_nki_invalid_material(name, value)
