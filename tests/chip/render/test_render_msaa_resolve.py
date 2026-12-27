"""Resolve linear multisample buffers with one masked record update per sample slot on Trainium.

The simulator cases of tests/render/texture/test_render_msaa_resolve.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_render_msaa_resolve', globals())
