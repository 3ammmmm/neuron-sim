"""Two-frame rigid pose sampling over per-camera shutter intervals for an external renderer on Trainium.

The simulator cases of tests/render/export/test_render_shutter_samples.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_shutter_samples', globals())
