"""Pixel-parallel nearest-depth reduction over one retained planar raster tile, on Trainium.

The simulator cases of tests/render/core/test_raster_planar_tile_depth.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Its cases call the simulator directly through test_raster_setup.execute; here the kernel launches on the chip.
replay('tests.render.core.test_raster_planar_tile_depth', globals(), direct=('execute',))
