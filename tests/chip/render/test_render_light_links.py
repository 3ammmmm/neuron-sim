"""Camera and light layer selection in original instance order on Trainium.

The simulator cases of tests/render/lighting/test_render_light_links.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_render_light_links', globals())
