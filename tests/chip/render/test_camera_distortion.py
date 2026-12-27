"""Brown-Conrady lens warp of batched pinhole raster frames on Trainium.

The simulator cases of tests/render/core/test_camera_distortion.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.core.test_camera_distortion', globals())
