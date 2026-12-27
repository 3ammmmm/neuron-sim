"""Spotlight cone weights, percentage-closer shadows and linear direct lighting of surface points on Trainium.

The simulator cases of tests/render/lighting/test_spotlight_shading.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_spotlight_shading', globals())
