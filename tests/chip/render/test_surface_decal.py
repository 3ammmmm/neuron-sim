"""Oriented box decals with layer-major receiver tiles and runtime atlas gathers on Trainium.

The simulator cases of tests/render/texture/test_surface_decal.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_surface_decal', globals())
