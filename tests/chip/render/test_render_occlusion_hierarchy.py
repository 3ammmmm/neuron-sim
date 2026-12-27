"""Same-frame depth pyramid occlusion test and stable submission of surviving instances on Trainium.

The simulator cases of tests/render/export/test_render_occlusion_hierarchy.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_occlusion_hierarchy', globals())
