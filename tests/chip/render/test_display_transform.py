"""Runtime camera exposure, Reinhard mapping and sRGB image output on Trainium.

The simulator cases of tests/render/texture/test_display_transform.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_display_transform', globals())
