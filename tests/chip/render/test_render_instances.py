"""External instance frames from current body poses and a static instance table on Trainium.

The simulator cases of tests/render/export/test_render_instances.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_instances', globals())
