"""Directional shadow cascades fitted to batched perspective cameras and filtered against per-cascade depth maps.

The simulator cases of tests/render/lighting/test_cascade_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_cascade_shadow', globals())
