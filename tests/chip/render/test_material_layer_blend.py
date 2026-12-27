"""Blend colour, roughness and tangent-space normals of material layers per pixel on Trainium.

The simulator cases of tests/render/core/test_material_layer_blend.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.core.test_material_layer_blend', globals())
