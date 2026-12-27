"""Nearest eligible instance, primitive and world position at queried pixels of layered camera images on Trainium.

The simulator cases of tests/render/core/test_render_pick.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.core.test_render_pick', globals())
