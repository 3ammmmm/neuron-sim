"""Sparse bind-space morph target blending with normalized normals and local bounds on Trainium.

The simulator cases of tests/render/export/test_render_morph_targets.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_morph_targets', globals())
