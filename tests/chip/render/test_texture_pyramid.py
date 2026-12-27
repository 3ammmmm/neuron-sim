"""Builds area-filtered finest-first mip chains for static regions of a runtime RGB atlas on Trainium.

The simulator cases of tests/render/texture/test_texture_pyramid.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_texture_pyramid', globals())
