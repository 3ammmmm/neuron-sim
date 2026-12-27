"""Stable per-view commits of removed, added, moved and rebound render instances on Trainium.

The simulator cases of tests/render/export/test_render_instance_delta.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_instance_delta', globals())
