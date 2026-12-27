"""Perspective depth fog on resident pixel tiles, with runtime camera ports on Trainium.

The simulator cases of tests/render/texture/test_depth_fog.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_depth_fog', globals())
