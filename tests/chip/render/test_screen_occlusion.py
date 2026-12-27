"""Screen-space ambient occlusion from twelve hemisphere probes per receiver with a 3x3 filter on Trainium.

The simulator cases of tests/render/texture/test_screen_occlusion.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_screen_occlusion', globals())
