"""Stable indexed draw batches grouped from a renderer's packed visibility frame on Trainium.

The simulator cases of tests/render/export/test_render_draw_batches.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_draw_batches', globals())
