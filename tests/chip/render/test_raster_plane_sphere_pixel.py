"""Resolve one retained camera-space primitive against one sphere for a single pixel on Trainium.

The simulator cases of tests/render/core/test_raster_plane_sphere_pixel.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Its cases call the simulator directly through test_raster_setup.execute; here the kernel launches on the chip.
replay('tests.render.core.test_raster_plane_sphere_pixel', globals(), direct=('execute',))
