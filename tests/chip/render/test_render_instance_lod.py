"""Screen-space level-of-detail selection with hysteresis for visible renderer instances on Trainium.

The simulator cases of tests/render/export/test_render_instance_lod.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_instance_lod', globals())
