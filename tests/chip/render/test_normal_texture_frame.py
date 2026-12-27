"""Runtime-bound tangent frames and tangent-space normal mapping on trn2 on Trainium.

The simulator cases of tests/render/texture/test_normal_texture_frame.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_normal_texture_frame', globals())
