"""Arbitrate one camera ray between a posed cylinder and a retained camera-space primitive, on Trainium.

The simulator cases of tests/render/core/test_raster_cylinder_depth.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Its cases call the simulator directly through test_raster_setup.execute; here the kernel launches on the chip.
replay('tests.render.core.test_raster_cylinder_depth', globals(), direct=('execute',))
