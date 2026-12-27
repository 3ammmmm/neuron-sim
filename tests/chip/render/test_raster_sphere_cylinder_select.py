"""Select the nearest sphere or cylinder hit on one world-space pixel ray per lane, on Trainium.

The simulator cases of tests/render/core/test_raster_sphere_cylinder_select.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Its cases call the simulator directly through test_raster_setup.execute; here the kernel launches on the chip.
replay('tests.render.core.test_raster_sphere_cylinder_select', globals(), direct=('execute',))
