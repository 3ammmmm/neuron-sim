"""Anisotropic midpoint filtering of runtime RGB atlas rectangles on trn2 on Trainium.

The simulator cases of tests/render/texture/test_texture_anisotropic.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_texture_anisotropic', globals())
