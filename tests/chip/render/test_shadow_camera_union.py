"""Shared directional shadow projections fitted to the union of batched camera frusta on Trainium.

The simulator cases of tests/render/lighting/test_shadow_camera_union.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_shadow_camera_union', globals())
