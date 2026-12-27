"""Samples color and normal mip chains along three world-axis projections and blends them by the surface normal.

The simulator cases of tests/render/texture/test_texture_triplanar.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_texture_triplanar', globals())
