"""Filters weighted UV footprints across sparse tiles that each map to their own mip chain on Trainium.

The simulator cases of tests/render/texture/test_texture_tile_set.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_texture_tile_set', globals())
