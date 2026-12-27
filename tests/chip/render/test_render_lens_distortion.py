"""Brown-Conrady sampling maps and ideal camera rays for batched camera views on Trainium.

The simulator cases of tests/render/core/test_render_lens_distortion.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.core.test_render_lens_distortion', globals())
