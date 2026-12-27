"""Two-sided homogeneous shadow rasterization on environment partitions on Trainium.

The simulator cases of tests/render/lighting/test_shadow_depth_pass.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_shadow_depth_pass', globals())
